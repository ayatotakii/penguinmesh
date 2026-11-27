//! A tetrahedral mesh that is changed in place: tetrahedra are replaced by
//! others that fill the same space (theory guide, volume meshing 3.3).

use std::cmp::Ordering;
use std::hash::{BuildHasherDefault, Hasher};

use super::delaunay::{NONE, Tetrahedralization};
use super::predicates::orient;
use crate::Error;
use crate::math::Vec3;

/// Tetrahedra with their neighbors. Every tetrahedron is positive.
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
    /// A number for every tetrahedron ever made, which is never given
    /// again: the one of the tetrahedron that has each number now.
    pub serial: Vec<u32>,
    /// For every tetrahedron ever made, by that number: the number it had
    /// in the mesh, and one of the tetrahedra that took its place when it
    /// was removed ([`NONE`] while it is there).
    history: Vec<(u32, u32)>,
    /// The tetrahedra at each point that is followed (see
    /// [`WorkMesh::follow`]), in no order.
    followed: std::collections::HashMap<u32, Vec<u32>, BuildHasherDefault<QuickHasher>>,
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
            serial: (0..start.tets.len() as u32).collect(),
            history: (0..start.tets.len() as u32).map(|t| (t, NONE)).collect(),
            followed: Default::default(),
        }
    }

    /// Keep, from now on, the tetrahedra at each of these points, for
    /// [`WorkMesh::followed_tets`]. It is for points whose tetrahedra
    /// [`WorkMesh::star`] may not all reach, as apexes of pyramids, whose
    /// pyramids part the tetrahedra around them into pieces.
    pub fn follow(&mut self, points: impl IntoIterator<Item = u32>) {
        for v in points {
            self.followed.insert(v, Vec::new());
        }
        for tet in 0..self.tets.len() {
            if self.alive[tet] {
                for v in self.tets[tet] {
                    if let Some(list) = self.followed.get_mut(&v) {
                        list.push(tet as u32);
                    }
                }
            }
        }
    }

    /// The tetrahedra at a followed point, in the order of their numbers;
    /// `None` for a point that is not followed.
    pub fn followed_tets(&self, v: u32) -> Option<Vec<u32>> {
        let mut tets = self.followed.get(&v)?.clone();
        tets.sort_unstable();
        Some(tets)
    }

    /// Take a tetrahedron that is removed off the lists of its followed
    /// points.
    fn unfollow(&mut self, tet: u32) {
        if self.followed.is_empty() {
            return;
        }
        for v in self.tets[tet as usize] {
            if let Some(list) = self.followed.get_mut(&v)
                && let Some(i) = list.iter().position(|&t| t == tet)
            {
                list.swap_remove(i);
            }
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

    /// The tetrahedron made as `serial` (see [`WorkMesh::serial`]) if it
    /// is still there, or else one of those that took its place in the
    /// end: a tetrahedron where it was. `None` if it was removed without
    /// being replaced.
    pub fn now_at(&self, mut serial: u32) -> Option<u32> {
        // Each step leads to a tetrahedron made later, so the walk ends.
        loop {
            let (tet, next) = *self.history.get(serial as usize)?;
            if self.alive[tet as usize] && self.serial[tet as usize] == serial {
                return Some(tet);
            }
            if next == NONE {
                return None;
            }
            serial = next;
        }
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
        // The faces of the hole, with the tetrahedron outside each.
        let mut sorted_old = old.to_vec();
        sorted_old.sort_unstable();
        let mut outside: FaceMap<u32> = FaceMap::new(2 * old.len() + 4);
        for &tet in old {
            for slot in 0..4 {
                let n = self.neighbors[tet as usize][slot];
                if n == NONE || sorted_old.binary_search(&n).is_err() {
                    outside.insert(face_key(self.tets[tet as usize], slot), n);
                }
            }
        }
        for &tet in old {
            self.alive[tet as usize] = false;
            self.unfollow(tet);
        }
        let label = old.first().map_or(0, |&tet| self.label[tet as usize]);
        let ids: Vec<u32> = turned.iter().map(|&tet| self.add(tet, label)).collect();
        if let Some(&first) = ids.first() {
            let next = self.serial[first as usize];
            for &tet in old {
                self.history[self.serial[tet as usize] as usize].1 = next;
            }
        }
        // Tetrahedra of the hole are free only now, so that none of the new
        // ones took the number of one that is still looked at above.
        self.free.extend(old.iter().rev());
        let mut open: FaceMap<(u32, usize)> = FaceMap::new(2 * turned.len());
        for (&id, tet) in ids.iter().zip(&turned) {
            for slot in 0..4 {
                let key = face_key(*tet, slot);
                if let Some((other, other_slot)) = open.remove(&key) {
                    self.neighbors[id as usize][slot] = other;
                    self.neighbors[other as usize][other_slot] = id;
                } else if let Some(n) = outside.remove(&key) {
                    self.neighbors[id as usize][slot] = n;
                    if n != NONE {
                        let back = (0..4)
                            .find(|&s| face_key(self.tets[n as usize], s) == key)
                            .expect("neighbors share a face");
                        self.neighbors[n as usize][back] = id;
                    }
                } else {
                    open.insert(key, (id, slot));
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

    /// Replace the tetrahedra of a cavity by the point `apex` joined to
    /// the faces around it: the same as [`WorkMesh::replace`] with those
    /// tetrahedra, made faster by what is known of them. Each face is
    /// given as a tetrahedron of the cavity and the slot of the corner
    /// opposite the face; the new tetrahedron has `apex` in that slot, and
    /// the caller has made sure that it is positive. Returns the numbers of
    /// the new tetrahedra, in the order of the faces.
    pub fn replace_cavity(
        &mut self,
        old: &[u32],
        faces: &[(u32, usize)],
        apex: u32,
    ) -> Result<Vec<u32>, Error> {
        let new: Vec<[u32; 4]> = faces
            .iter()
            .map(|&(tet, slot)| {
                let mut t = self.tets[tet as usize];
                t[slot] = apex;
                t
            })
            .collect();
        let outside: Vec<u32> = faces
            .iter()
            .map(|&(tet, slot)| self.neighbors[tet as usize][slot])
            .collect();
        for &tet in old {
            self.alive[tet as usize] = false;
            self.unfollow(tet);
        }
        let label = old.first().map_or(0, |&tet| self.label[tet as usize]);
        let ids: Vec<u32> = new.iter().map(|&tet| self.add(tet, label)).collect();
        if let Some(&first) = ids.first() {
            let next = self.serial[first as usize];
            for &tet in old {
                self.history[self.serial[tet as usize] as usize].1 = next;
            }
        }
        self.free.extend(old.iter().rev());
        // The face opposite the apex is the face of the cavity: across it
        // lies what lay across it before.
        let mut inner: Vec<((u32, u32), u32, usize)> = Vec::with_capacity(3 * new.len());
        for (k, (&id, tet)) in ids.iter().zip(&new).enumerate() {
            let (was, slot) = faces[k];
            let n = outside[k];
            self.neighbors[id as usize][slot] = n;
            if n != NONE {
                let back = self.neighbors[n as usize]
                    .iter()
                    .position(|&m| m == was)
                    .expect("neighbors know each other");
                self.neighbors[n as usize][back] = id;
            }
            // The other faces have the apex and an edge of the face of the
            // cavity; two new tetrahedra share each such edge.
            for s in 0..4 {
                if s != slot {
                    let ends: Vec<u32> = (0..4)
                        .filter(|&i| i != s && i != slot)
                        .map(|i| tet[i])
                        .collect();
                    inner.push(((ends[0].min(ends[1]), ends[0].max(ends[1])), id, s));
                }
            }
            for &v in tet {
                self.point_tet[v as usize] = id;
            }
        }
        inner.sort_unstable();
        for pair in inner.chunks(2) {
            match pair {
                [(e, a, sa), (f, b, sb)] if e == f => {
                    self.neighbors[*a as usize][*sa] = *b;
                    self.neighbors[*b as usize][*sb] = *a;
                }
                _ => {
                    return Err(Error::Failed(
                        "the faces around a cavity do not close up".into(),
                    ));
                }
            }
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
            self.unfollow(tet);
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
        let id = self.make(tet, label);
        for v in tet {
            if let Some(list) = self.followed.get_mut(&v) {
                list.push(id);
            }
        }
        id
    }

    fn make(&mut self, tet: [u32; 4], label: u32) -> u32 {
        match self.free.pop() {
            Some(id) => {
                self.serial[id as usize] = self.history.len() as u32;
                self.history.push((id, NONE));
                self.label[id as usize] = label;
                self.tets[id as usize] = tet;
                self.neighbors[id as usize] = [NONE; 4];
                self.alive[id as usize] = true;
                id
            }
            None => {
                self.label.push(label);
                self.serial.push(self.history.len() as u32);
                self.history.push((self.tets.len() as u32, NONE));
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

/// Faces with something for each, to be looked up by their points: in a
/// list while there are few, in a hash map when there are many. Either
/// way only looked up, so the choice changes no result.
enum FaceMap<V> {
    Few(Vec<([u32; 3], V)>),
    Many(std::collections::HashMap<[u32; 3], V, BuildHasherDefault<QuickHasher>>),
}

impl<V> FaceMap<V> {
    /// Above this many faces, a list is slower than a hash map.
    const FEW: usize = 24;

    fn new(expected: usize) -> Self {
        if expected <= Self::FEW {
            FaceMap::Few(Vec::with_capacity(expected))
        } else {
            FaceMap::Many(std::collections::HashMap::with_capacity_and_hasher(
                expected,
                BuildHasherDefault::default(),
            ))
        }
    }

    fn insert(&mut self, face: [u32; 3], value: V) {
        match self {
            FaceMap::Few(list) => list.push((face, value)),
            FaceMap::Many(map) => {
                map.insert(face, value);
            }
        }
    }

    fn remove(&mut self, face: &[u32; 3]) -> Option<V> {
        match self {
            FaceMap::Few(list) => {
                let at = list.iter().position(|(f, _)| f == face)?;
                Some(list.swap_remove(at).1)
            }
            FaceMap::Many(map) => map.remove(face),
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            FaceMap::Few(list) => list.is_empty(),
            FaceMap::Many(map) => map.is_empty(),
        }
    }
}

/// A set of keys made of point numbers, looked up with [`QuickHasher`].
pub type QuickSet<T> = std::collections::HashSet<T, BuildHasherDefault<QuickHasher>>;
/// A hash map with [`QuickHasher`]: only for looking things up, as it is
/// gone through in no fixed order.
pub type QuickMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<QuickHasher>>;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::delaunay::delaunay;

    /// Points in general position, and a mesh of them.
    fn sample() -> WorkMesh {
        let points: Vec<Vec3> = (0..60)
            .map(|i| {
                let t = f64::from(i);
                [
                    (t * 0.71).sin(),
                    (t * 1.37).cos(),
                    (t * 0.29).sin() * (t * 0.5).cos(),
                ]
            })
            .collect();
        WorkMesh::new(&delaunay(&points).unwrap())
    }

    /// The tetrahedra at a point that do not have it: those around a
    /// point that is put at a corner's place form a cavity.
    fn cavity_of(mesh: &WorkMesh, v: u32) -> (Vec<u32>, Vec<(u32, usize)>) {
        let star = mesh.star(v);
        let faces = star
            .iter()
            .map(|&t| {
                (
                    t,
                    mesh.tets[t as usize].iter().position(|&w| w == v).unwrap(),
                )
            })
            .collect();
        (star, faces)
    }

    #[test]
    fn a_cavity_is_replaced_as_replace_does() {
        let mesh = sample();
        // A point a little off a point inside: its star is a cavity seen
        // from there.
        let v = (8..60)
            .find(|&v| {
                mesh.star(v)
                    .iter()
                    .all(|&t| mesh.neighbors[t as usize].iter().all(|&n| n != NONE))
            })
            .expect("a point inside");
        let (old, faces) = cavity_of(&mesh, v);
        let mut by_cavity = mesh.clone();
        let mut by_replace = mesh.clone();
        let apex = by_cavity.add_point(mesh.point(v));
        by_replace.add_point(mesh.point(v));
        let new: Vec<[u32; 4]> = faces
            .iter()
            .map(|&(t, slot)| {
                let mut tet = mesh.tets[t as usize];
                tet[slot] = apex;
                tet
            })
            .collect();
        let a = by_cavity.replace_cavity(&old, &faces, apex).unwrap();
        let b = by_replace.replace(&old, &new).unwrap();
        assert_eq!(a, b);
        assert_eq!(by_cavity.tets, by_replace.tets);
        assert_eq!(by_cavity.neighbors, by_replace.neighbors);
        assert_eq!(by_cavity.alive, by_replace.alive);
    }

    // The tetrahedra kept for followed points are those at them, however
    // the mesh is changed.
    #[test]
    fn the_tetrahedra_at_followed_points_are_kept() {
        let mut mesh = sample();
        let followed: Vec<u32> = (0..60).collect();
        mesh.follow(followed.iter().copied());
        let at = |mesh: &WorkMesh, v: u32| -> Vec<u32> {
            mesh.live()
                .filter(|&t| mesh.tets[t as usize].contains(&v))
                .collect()
        };
        let lists = |mesh: &WorkMesh| -> Vec<Option<Vec<u32>>> {
            followed.iter().map(|&v| mesh.followed_tets(v)).collect()
        };
        let agree = |mesh: &WorkMesh| {
            followed
                .iter()
                .all(|&v| mesh.followed_tets(v) == Some(at(mesh, v)))
        };
        assert!(agree(&mesh));
        let before = lists(&mesh);
        let v = (8..60)
            .find(|&v| {
                mesh.star(v)
                    .iter()
                    .all(|&t| mesh.neighbors[t as usize].iter().all(|&n| n != NONE))
            })
            .expect("a point inside");
        // By a cavity, by replacing, and by removing.
        let (old, faces) = cavity_of(&mesh, v);
        let apex = mesh.add_point(mesh.point(v));
        mesh.replace_cavity(&old, &faces, apex).unwrap();
        assert!(agree(&mesh));
        let (old, faces) = cavity_of(&mesh, apex);
        let second = mesh.add_point(mesh.point(v));
        let new: Vec<[u32; 4]> = (faces.iter())
            .map(|&(t, slot)| {
                let mut tet = mesh.tets[t as usize];
                tet[slot] = second;
                tet
            })
            .collect();
        mesh.replace(&old, &new).unwrap();
        assert!(agree(&mesh));
        let some: Vec<u32> = mesh.live().take(5).collect();
        mesh.remove(&some);
        assert!(agree(&mesh));
        assert_ne!(lists(&mesh), before);
        assert_eq!(mesh.followed_tets(second), None);
    }

    #[test]
    fn a_removed_tetrahedron_leads_to_what_took_its_place() {
        let mut mesh = sample();
        let v = (8..60)
            .find(|&v| {
                mesh.star(v)
                    .iter()
                    .all(|&t| mesh.neighbors[t as usize].iter().all(|&n| n != NONE))
            })
            .expect("a point inside");
        let (old, faces) = cavity_of(&mesh, v);
        let serials: Vec<u32> = old.iter().map(|&t| mesh.serial[t as usize]).collect();
        // Twice over, so that numbers are given again.
        let apex = mesh.add_point(mesh.point(v));
        let new = mesh.replace_cavity(&old, &faces, apex).unwrap();
        let (again, faces) = cavity_of(&mesh, apex);
        let second = mesh.add_point(mesh.point(v));
        let newest = mesh.replace_cavity(&again, &faces, second).unwrap();
        assert!(
            new.iter()
                .all(|t| !mesh.alive[*t as usize] || newest.contains(t))
        );
        for serial in serials {
            let now = mesh.now_at(serial).unwrap();
            assert!(mesh.alive[now as usize] && newest.contains(&now));
        }
    }
}
