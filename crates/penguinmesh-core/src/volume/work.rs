//! A tetrahedral mesh that is changed in place: tetrahedra are replaced by
//! others that fill the same space (theory guide, volume meshing 3.3).

use std::cmp::Ordering;
use std::hash::{BuildHasherDefault, Hasher};

use super::delaunay::{NONE, Tetrahedralization};
use super::predicates::orient;
use crate::Error;
use crate::math::Vec3;

/// Tetrahedra with their neighbours. Every tetrahedron is positive.
/// Removed tetrahedra leave a gap that later ones fill, so the numbers of
/// the others stay.
#[derive(Debug, Clone)]
pub struct WorkMesh {
    pub points: Vec<Vec3>,
    pub tets: Vec<[u32; 4]>,
    /// The tetrahedron across the face opposite each corner, or [`NONE`].
    pub neighbors: Vec<[u32; 4]>,
    pub alive: Vec<bool>,
    /// A number for every tetrahedron that its replacements inherit, for
    /// telling regions apart.
    pub label: Vec<u32>,
    /// Removed tetrahedra that can be used again, last first.
    free: Vec<u32>,
    /// One tetrahedron at every point.
    point_tet: Vec<u32>,
}

impl WorkMesh {
    pub fn new(start: &Tetrahedralization) -> Self {
        let mut point_tet = vec![NONE; start.points.len()];
        for (t, tet) in start.tets.iter().enumerate() {
            for &v in tet {
                point_tet[v as usize] = t as u32;
            }
        }
        WorkMesh {
            points: start.points.clone(),
            tets: start.tets.clone(),
            neighbors: start.neighbors.clone(),
            alive: vec![true; start.tets.len()],
            label: vec![0; start.tets.len()],
            free: Vec::new(),
            point_tet,
        }
    }

    pub fn point(&self, v: u32) -> Vec3 {
        self.points[v as usize]
    }

    pub fn corners(&self, tet: u32) -> [Vec3; 4] {
        self.tets[tet as usize].map(|v| self.points[v as usize])
    }

    /// The tetrahedra that are left, in the order of their numbers.
    pub fn live(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.tets.len() as u32).filter(|&t| self.alive[t as usize])
    }

    /// The tetrahedra at a point, the nearest in number of steps first.
    pub fn star(&self, v: u32) -> Vec<u32> {
        let mut star = Vec::new();
        self.search_star(v, &mut star, |_| false);
        star
    }

    /// Go through the tetrahedra at the point `v` in the order of
    /// [`WorkMesh::star`], collecting them in `star`, and stop at the
    /// first for which `wanted` holds.
    fn search_star(
        &self,
        v: u32,
        star: &mut Vec<u32>,
        wanted: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        let first = self.point_tet[v as usize];
        // A point that lost its tetrahedra may still name one.
        if first == NONE || !self.alive[first as usize] || !self.tets[first as usize].contains(&v) {
            return None;
        }
        star.push(first);
        if wanted(first) {
            return Some(first);
        }
        let mut next = 0;
        while next < star.len() {
            let tet = star[next];
            next += 1;
            for (slot, &n) in self.neighbors[tet as usize].iter().enumerate() {
                // The face opposite the point leads away from it.
                if n != NONE && self.tets[tet as usize][slot] != v && !star.contains(&n) {
                    star.push(n);
                    if wanted(n) {
                        return Some(n);
                    }
                }
            }
        }
        None
    }

    /// A tetrahedron with the edge `u`–`v`, if the edge is in the mesh:
    /// the first in the order of [`WorkMesh::star`] of `u`.
    pub fn tet_with_edge(&self, u: u32, v: u32) -> Option<u32> {
        self.search_star(u, &mut Vec::with_capacity(32), |t| {
            self.tets[t as usize].contains(&v)
        })
    }

    /// A tetrahedron with the face `a`, `b`, `c`, if the face is in the mesh.
    pub fn tet_with_face(&self, [a, b, c]: [u32; 3]) -> Option<u32> {
        self.search_star(a, &mut Vec::with_capacity(32), |t| {
            let tet = self.tets[t as usize];
            tet.contains(&b) && tet.contains(&c)
        })
    }

    /// The points around the edge `u`–`v` in turn, and the tetrahedra
    /// between them: tetrahedron `i` has the corners `u`, `v`, `ring[i]`
    /// and `ring[i + 1]`. `None` if the edge is not in the mesh or lies on
    /// the outside.
    pub fn ring(&self, u: u32, v: u32) -> Option<(Vec<u32>, Vec<u32>)> {
        let first = self.tet_with_edge(u, v)?;
        let others = |tet: u32| {
            let mut rest = self.tets[tet as usize]
                .into_iter()
                .filter(|&w| w != u && w != v);
            (
                rest.next().expect("four corners"),
                rest.next().expect("four corners"),
            )
        };
        let (start, mut ahead) = others(first);
        let (mut ring, mut tets) = (vec![start], vec![first]);
        let mut tet = first;
        let mut behind = start;
        loop {
            if ahead == start {
                return Some((ring, tets));
            }
            ring.push(ahead);
            // Leave through the face that does not have the point behind.
            let slot = self.tets[tet as usize].iter().position(|&w| w == behind)?;
            let next = self.neighbors[tet as usize][slot];
            if next == NONE {
                return None;
            }
            let (p, q) = others(next);
            behind = ahead;
            ahead = if p == behind { q } else { p };
            tet = next;
            tets.push(tet);
        }
    }

    /// The number of tetrahedra around the edge `u`–`v`, counted from the
    /// tetrahedron `tet`, which has the edge. `None` if the edge lies on
    /// the outside. It is the length of [`WorkMesh::ring`], found without
    /// looking for where that begins.
    pub fn ring_len(&self, tet: u32, u: u32, v: u32) -> Option<usize> {
        let others = |tet: u32| {
            let mut rest = self.tets[tet as usize]
                .into_iter()
                .filter(|&w| w != u && w != v);
            (
                rest.next().expect("four corners"),
                rest.next().expect("four corners"),
            )
        };
        let (start, mut ahead) = others(tet);
        let (mut at, mut behind, mut count) = (tet, start, 1);
        while ahead != start {
            let slot = self.tets[at as usize].iter().position(|&w| w == behind)?;
            let next = self.neighbors[at as usize][slot];
            if next == NONE {
                return None;
            }
            let (p, q) = others(next);
            behind = ahead;
            ahead = if p == behind { q } else { p };
            at = next;
            count += 1;
        }
        Some(count)
    }

    /// Replace the tetrahedra `old` by `new`, which must fill the same
    /// space. The new ones are turned positive; a flat one is refused, and
    /// then nothing is changed. Returns the numbers of the new tetrahedra.
    pub fn replace(&mut self, old: &[u32], new: &[[u32; 4]]) -> Result<Vec<u32>, Error> {
        let mut turned = Vec::with_capacity(new.len());
        for tet in new {
            let [a, b, c, d] = tet.map(|v| self.points[v as usize]);
            turned.push(match orient(a, b, c, d) {
                Ordering::Greater => *tet,
                Ordering::Less => [tet[1], tet[0], tet[2], tet[3]],
                Ordering::Equal => {
                    return Err(Error::Failed("a flat tetrahedron was refused".into()));
                }
            });
        }
        // The faces of the hole, with the tetrahedron outside each. There
        // are few, so they are looked up one by one.
        let mut outside: Vec<([u32; 3], u32)> = Vec::with_capacity(2 * old.len() + 4);
        for &tet in old {
            for slot in 0..4 {
                let n = self.neighbors[tet as usize][slot];
                if n == NONE || !old.contains(&n) {
                    outside.push((face_key(self.tets[tet as usize], slot), n));
                }
            }
        }
        for &tet in old {
            self.alive[tet as usize] = false;
        }
        let label = old.first().map_or(0, |&tet| self.label[tet as usize]);
        let ids: Vec<u32> = turned.iter().map(|&tet| self.add(tet, label)).collect();
        // Tetrahedra of the hole are free only now, so that none of the new
        // ones took the number of one that is still looked at above.
        self.free.extend(old.iter().rev());
        let mut open: Vec<([u32; 3], (u32, usize))> = Vec::with_capacity(2 * turned.len());
        for (&id, tet) in ids.iter().zip(&turned) {
            for slot in 0..4 {
                let key = face_key(*tet, slot);
                if let Some(at) = open.iter().position(|(face, _)| *face == key) {
                    let (_, (other, other_slot)) = open.swap_remove(at);
                    self.neighbors[id as usize][slot] = other;
                    self.neighbors[other as usize][other_slot] = id;
                } else if let Some(at) = outside.iter().position(|(face, _)| *face == key) {
                    let (_, n) = outside.swap_remove(at);
                    self.neighbors[id as usize][slot] = n;
                    if n != NONE {
                        let back = (0..4)
                            .find(|&s| face_key(self.tets[n as usize], s) == key)
                            .expect("neighbours share a face");
                        self.neighbors[n as usize][back] = id;
                    }
                } else {
                    open.push((key, (id, slot)));
                }
            }
            for &v in tet {
                self.point_tet[v as usize] = id;
            }
        }
        if !open.is_empty() || !outside.is_empty() {
            return Err(Error::Failed(
                "tetrahedra were replaced by others that do not fit".into(),
            ));
        }
        Ok(ids)
    }

    /// Add a point that no tetrahedron uses yet, and return its number.
    pub fn add_point(&mut self, p: Vec3) -> u32 {
        self.points.push(p);
        self.point_tet.push(NONE);
        (self.points.len() - 1) as u32
    }

    /// Take tetrahedra out of the mesh. The faces they shared with others
    /// become faces on the outside.
    pub fn remove(&mut self, tets: &[u32]) {
        for &tet in tets {
            self.alive[tet as usize] = false;
        }
        for &tet in tets {
            for n in self.neighbors[tet as usize] {
                if n != NONE && self.alive[n as usize] {
                    for back in &mut self.neighbors[n as usize] {
                        if *back == tet {
                            *back = NONE;
                        }
                    }
                }
            }
            self.neighbors[tet as usize] = [NONE; 4];
        }
        self.free.extend(tets.iter().rev());
        self.point_tet.fill(NONE);
        for tet in 0..self.tets.len() {
            if self.alive[tet] {
                for v in self.tets[tet] {
                    self.point_tet[v as usize] = tet as u32;
                }
            }
        }
    }

    fn add(&mut self, tet: [u32; 4], label: u32) -> u32 {
        match self.free.pop() {
            Some(id) => {
                self.label[id as usize] = label;
                self.tets[id as usize] = tet;
                self.neighbors[id as usize] = [NONE; 4];
                self.alive[id as usize] = true;
                id
            }
            None => {
                self.label.push(label);
                self.tets.push(tet);
                self.neighbors.push([NONE; 4]);
                self.alive.push(true);
                (self.tets.len() - 1) as u32
            }
        }
    }
}

/// A quick hash for keys made of point numbers (the FxHash of the Rust
/// compiler). It is used for looking keys up only, never for going
/// through a set in order, so it cannot change a result.
#[derive(Default, Clone, Copy)]
pub struct QuickHasher(u64);

impl QuickHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for QuickHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// A set of keys made of point numbers, looked up with [`QuickHasher`].
pub type QuickSet<T> = std::collections::HashSet<T, BuildHasherDefault<QuickHasher>>;

/// The corners of the face opposite a corner, smallest first.
pub fn face_key(tet: [u32; 4], slot: usize) -> [u32; 3] {
    let mut face = [
        tet[(slot + 1) % 4],
        tet[(slot + 2) % 4],
        tet[(slot + 3) % 4],
    ];
    face.sort_unstable();
    face
}
