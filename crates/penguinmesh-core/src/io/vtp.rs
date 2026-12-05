//! VTK XML PolyData (`.vtp`) files, as VTK, ParaView, pyvista and meshio
//! write them: reading surfaces.
//!
//! The file is XML, with its numbers in `DataArray` elements: as text
//! (`format="ascii"`), as base64 in the element (`format="binary"`), or
//! in one block after the other elements (`format="appended"`), which is
//! base64 or raw bytes. With raw bytes the file is not text, so it is
//! read as bytes throughout. Of XML, only what these files have is read:
//! elements, their attributes and their text.

use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;

use super::cells::{CellKind, surface};
use crate::math::Vec3;
use crate::surface::Quads;
use crate::{Error, TriMesh};

/// The compressor whose arrays are read.
const ZLIB: &str = "vtkZLibDataCompressor";

fn bad(what: impl std::fmt::Display) -> Error {
    Error::Format(format!("VTP: {what}"))
}

/// Read a VTK XML PolyData file as a surface, with its quadrilaterals,
/// each as two of the triangles.
///
/// The polygons (`Polys`) are the faces: those of three points are
/// triangles, those of four quadrilaterals, and others are not read, as
/// in a legacy VTK file. A triangle strip (`Strips`) is its triangles,
/// which go around the same way. Vertices (`Verts`), lines (`Lines`) and
/// the data on points and cells are left out. The pieces of a file are
/// one surface: the points and faces of each follow those of the one
/// before.
pub fn read_vtp(bytes: &[u8]) -> Result<(TriMesh, Quads), Error> {
    let (encoding, pieces) = scan(bytes)?;
    let mut points: Vec<Vec3> = Vec::new();
    let mut cells: Vec<(CellKind, Vec<u32>)> = Vec::new();
    for piece in &pieces {
        let first = points.len();
        let coordinates = match &piece.coordinates {
            Some(array) => encoding.reals(array)?,
            None => Vec::new(),
        };
        if piece.points.checked_mul(3) != Some(coordinates.len()) {
            return Err(bad(format!(
                "a piece of {} has {}",
                crate::words::count(piece.points, "point"),
                crate::words::count(coordinates.len(), "coordinate")
            )));
        }
        points.extend(coordinates.as_chunks::<3>().0);
        if u32::try_from(points.len()).is_err() {
            return Err(bad("there are more points than can be numbered"));
        }
        for polygon in encoding.cells(&piece.polys, "Polys", piece.points, first)? {
            let kind = match polygon.len() {
                3 => CellKind::Triangle,
                4 => CellKind::Quad,
                corners => {
                    return Err(bad(format!(
                        "a polygon of {} is not read (only triangles and quadrilaterals are)",
                        crate::words::count(corners, "point")
                    )));
                }
            };
            cells.push((kind, polygon));
        }
        for strip in encoding.cells(&piece.strips, "Strips", piece.points, first)? {
            if strip.len() < 3 {
                return Err(bad(format!(
                    "a triangle strip of {} has no triangle",
                    crate::words::count(strip.len(), "point")
                )));
            }
            // Every second triangle of a strip goes around the other way
            // as its points come: two of them are swapped.
            for (k, t) in strip.windows(3).enumerate() {
                let triangle = if k % 2 == 0 {
                    [t[0], t[1], t[2]]
                } else {
                    [t[1], t[0], t[2]]
                };
                cells.push((CellKind::Triangle, triangle.to_vec()));
            }
        }
    }
    Ok(surface(points, &cells))
}

/// A `Piece` of the file: how many points it has, and its arrays that are
/// read.
#[derive(Default)]
struct Piece<'a> {
    points: usize,
    coordinates: Option<Array<'a>>,
    polys: Cells<'a>,
    strips: Cells<'a>,
}

/// The cells of one kind of a piece: `connectivity` has the points of
/// all the cells one after another, and `offsets` has for each cell where
/// its points end in `connectivity`.
#[derive(Default)]
struct Cells<'a> {
    count: usize,
    connectivity: Option<Array<'a>>,
    offsets: Option<Array<'a>>,
}

/// A `DataArray` element.
struct Array<'a> {
    /// What the numbers are, for messages: "the points".
    what: &'static str,
    kind: Number,
    data: Data<'a>,
}

/// Where the numbers of an array are.
enum Data<'a> {
    /// The text of the element, as numbers.
    Ascii(&'a [u8]),
    /// The text of the element, as base64.
    Inline(&'a [u8]),
    /// In the appended data, from this offset.
    Appended(usize),
}

/// The number types of arrays, by the names the file has for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Number {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
}

impl Number {
    fn named(name: &str) -> Option<Number> {
        Some(match name {
            "Int8" => Number::Int8,
            "UInt8" => Number::UInt8,
            "Int16" => Number::Int16,
            "UInt16" => Number::UInt16,
            "Int32" => Number::Int32,
            "UInt32" => Number::UInt32,
            "Int64" => Number::Int64,
            "UInt64" => Number::UInt64,
            "Float32" => Number::Float32,
            "Float64" => Number::Float64,
            _ => return None,
        })
    }

    /// The bytes of one number.
    fn size(self) -> usize {
        match self {
            Number::Int8 | Number::UInt8 => 1,
            Number::Int16 | Number::UInt16 => 2,
            Number::Int32 | Number::UInt32 | Number::Float32 => 4,
            Number::Int64 | Number::UInt64 | Number::Float64 => 8,
        }
    }
}

/// How the arrays of a file are written: what its `VTKFile` element says,
/// and its appended data.
struct Encoding<'a> {
    big_endian: bool,
    /// The bytes of each of the sizes that come before the data of a
    /// binary array: 4 (`UInt32`) or 8 (`UInt64`).
    header: usize,
    compressor: Option<&'a str>,
    appended: Option<Appended<'a>>,
}

/// The appended data, from after its `_`.
#[derive(Clone, Copy)]
enum Appended<'a> {
    Raw(&'a [u8]),
    Base64(&'a [u8]),
}

impl Encoding<'_> {
    /// The numbers of an array, as reals.
    fn reals(&self, array: &Array) -> Result<Vec<f64>, Error> {
        let read = || -> Result<Vec<f64>, String> {
            if let Data::Ascii(text) = array.data {
                return words(text)
                    .map(|word| parse(word).ok_or_else(|| not_a(word, "number")))
                    .collect();
            }
            let bytes = self.binary(array)?;
            let big = self.big_endian;
            Ok(match array.kind {
                Number::Int8 => numbers(&bytes, big, |b| f64::from(i8::from_le_bytes(b))).collect(),
                Number::UInt8 => {
                    numbers(&bytes, big, |b| f64::from(u8::from_le_bytes(b))).collect()
                }
                Number::Int16 => {
                    numbers(&bytes, big, |b| f64::from(i16::from_le_bytes(b))).collect()
                }
                Number::UInt16 => {
                    numbers(&bytes, big, |b| f64::from(u16::from_le_bytes(b))).collect()
                }
                Number::Int32 => {
                    numbers(&bytes, big, |b| f64::from(i32::from_le_bytes(b))).collect()
                }
                Number::UInt32 => {
                    numbers(&bytes, big, |b| f64::from(u32::from_le_bytes(b))).collect()
                }
                Number::Int64 => numbers(&bytes, big, |b| i64::from_le_bytes(b) as f64).collect(),
                Number::UInt64 => numbers(&bytes, big, |b| u64::from_le_bytes(b) as f64).collect(),
                Number::Float32 => {
                    numbers(&bytes, big, |b| f64::from(f32::from_le_bytes(b))).collect()
                }
                Number::Float64 => numbers(&bytes, big, f64::from_le_bytes).collect(),
            })
        };
        read().map_err(|why| bad(format!("{}: {why}", array.what)))
    }

    /// The numbers of an array that counts or numbers things: whole
    /// numbers, none negative.
    fn counts(&self, array: &Array) -> Result<Vec<u64>, Error> {
        let read = || -> Result<Vec<u64>, String> {
            if matches!(array.kind, Number::Float32 | Number::Float64) {
                return Err(format!(
                    "numbers of type {:?} are not whole numbers",
                    array.kind
                ));
            }
            if let Data::Ascii(text) = array.data {
                return words(text)
                    .map(|word| parse(word).ok_or_else(|| not_a(word, "whole number, 0 or more")))
                    .collect();
            }
            let bytes = self.binary(array)?;
            let big = self.big_endian;
            let signed = |i: i64| u64::try_from(i).map_err(|_| format!("{i} is negative"));
            match array.kind {
                Number::Int8 => {
                    numbers(&bytes, big, |b| signed(i8::from_le_bytes(b).into())).collect()
                }
                Number::Int16 => {
                    numbers(&bytes, big, |b| signed(i16::from_le_bytes(b).into())).collect()
                }
                Number::Int32 => {
                    numbers(&bytes, big, |b| signed(i32::from_le_bytes(b).into())).collect()
                }
                Number::Int64 => numbers(&bytes, big, |b| signed(i64::from_le_bytes(b))).collect(),
                Number::UInt8 => {
                    Ok(numbers(&bytes, big, |b| u8::from_le_bytes(b).into()).collect())
                }
                Number::UInt16 => {
                    Ok(numbers(&bytes, big, |b| u16::from_le_bytes(b).into()).collect())
                }
                Number::UInt32 => {
                    Ok(numbers(&bytes, big, |b| u32::from_le_bytes(b).into()).collect())
                }
                Number::UInt64 | Number::Float32 | Number::Float64 => {
                    Ok(numbers(&bytes, big, u64::from_le_bytes).collect())
                }
            }
        };
        read().map_err(|why| bad(format!("{}: {why}", array.what)))
    }

    /// The bytes of the numbers of an array that is not text: whole
    /// numbers of its type.
    ///
    /// Without a compressor, the array is the number of its bytes, then
    /// the bytes. With one, it is the number of blocks, the size of a
    /// block before it was compressed, the size of the last block if it
    /// is smaller (0 if it is not), and the size of each compressed
    /// block; then the compressed blocks.
    fn binary(&self, array: &Array) -> Result<Vec<u8>, String> {
        let mut source = match array.data {
            Data::Ascii(text) | Data::Inline(text) => Source::base64(text),
            Data::Appended(offset) => {
                let past = || format!("its offset {offset} is past the end of the appended data");
                match self.appended {
                    None => return Err("the file has no appended data".into()),
                    Some(Appended::Raw(bytes)) => {
                        Source::Raw(bytes.get(offset..).ok_or_else(past)?)
                    }
                    Some(Appended::Base64(text)) => {
                        Source::base64(text.get(offset..).ok_or_else(past)?)
                    }
                }
            }
        };
        let bytes = match self.compressor {
            None => {
                let size = self.sizes(&mut source, 1)?[0];
                source.take(size)?
            }
            Some(ZLIB) => {
                let head = self.sizes(&mut source, 3)?;
                let (blocks, full, last) = (head[0], head[1], head[2]);
                let compressed = self.sizes(&mut source, blocks)?;
                let mut bytes = Vec::new();
                for (k, &size) in compressed.iter().enumerate() {
                    let expected = if k + 1 == blocks && last != 0 {
                        last
                    } else {
                        full
                    };
                    // The limit keeps a block from growing past the size
                    // the file gives for it.
                    let block = decompress_to_vec_zlib_with_limit(&source.take(size)?, expected)
                        .map_err(|_| "a compressed block cannot be expanded".to_string())?;
                    if block.len() != expected {
                        return Err(format!(
                            "a compressed block has {} bytes, not {expected}",
                            block.len()
                        ));
                    }
                    bytes.extend_from_slice(&block);
                }
                bytes
            }
            Some(other) => {
                return Err(format!(
                    "the compressor '{other}' is not read (only {ZLIB} is)"
                ));
            }
        };
        if bytes.len() % array.kind.size() != 0 {
            return Err(format!(
                "{} bytes are not numbers of type {:?}",
                bytes.len(),
                array.kind
            ));
        }
        Ok(bytes)
    }

    /// The next `count` sizes that come before the data of a binary
    /// array.
    fn sizes(&self, source: &mut Source, count: usize) -> Result<Vec<usize>, String> {
        let bytes = source.take(count.checked_mul(self.header).ok_or_else(ends_early)?)?;
        let sizes: Vec<u64> = if self.header == 8 {
            numbers(&bytes, self.big_endian, u64::from_le_bytes).collect()
        } else {
            numbers(&bytes, self.big_endian, |b| u32::from_le_bytes(b).into()).collect()
        };
        sizes
            .into_iter()
            .map(|size| usize::try_from(size).map_err(|_| ends_early()))
            .collect()
    }

    /// The cells of one kind of a piece, each as its points, numbered as
    /// the whole file numbers them: `first` is the number of the first
    /// of the `points` of the piece. `name` is the element they are in.
    fn cells(
        &self,
        cells: &Cells,
        name: &str,
        points: usize,
        first: usize,
    ) -> Result<Vec<Vec<u32>>, Error> {
        if cells.count == 0 {
            return Ok(Vec::new());
        }
        let (Some(connectivity), Some(offsets)) = (&cells.connectivity, &cells.offsets) else {
            return Err(bad(format!(
                "{name} has {} without connectivity and offsets",
                crate::words::count(cells.count, "cell")
            )));
        };
        let connectivity = self.counts(connectivity)?;
        let offsets = self.counts(offsets)?;
        if offsets.len() != cells.count {
            return Err(bad(format!(
                "{name} has {} for {}",
                crate::words::count(offsets.len(), "offset"),
                crate::words::count(cells.count, "cell")
            )));
        }
        let mut lists = Vec::with_capacity(offsets.len());
        let mut from = 0;
        for &offset in &offsets {
            let to = usize::try_from(offset)
                .ok()
                .filter(|&to| from <= to && to <= connectivity.len())
                .ok_or_else(|| {
                    bad(format!(
                        "the offset {offset} of {name} is not in its connectivity, after the \
                         one before"
                    ))
                })?;
            let list = connectivity[from..to]
                .iter()
                .map(|&point| {
                    usize::try_from(point)
                        .ok()
                        .filter(|&point| point < points)
                        // The points of the file were found to be few
                        // enough to number.
                        .map(|point| (first + point) as u32)
                        .ok_or_else(|| bad(format!("{name}: there is no point {point}")))
                })
                .collect::<Result<Vec<u32>, Error>>()?;
            lists.push(list);
            from = to;
        }
        Ok(lists)
    }
}

fn ends_early() -> String {
    "the data ends early".into()
}

/// The numbers of `bytes`, each made by `read` from its `N` bytes in
/// little-endian order.
fn numbers<'a, const N: usize, T>(
    bytes: &'a [u8],
    big_endian: bool,
    read: impl Fn([u8; N]) -> T + 'a,
) -> impl Iterator<Item = T> + 'a {
    bytes.as_chunks::<N>().0.iter().map(move |&chunk| {
        let mut number = chunk;
        if big_endian {
            number.reverse();
        }
        read(number)
    })
}

/// The words of a text of numbers.
fn words(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    text.split(u8::is_ascii_whitespace)
        .filter(|word| !word.is_empty())
}

fn parse<T: std::str::FromStr>(word: &[u8]) -> Option<T> {
    std::str::from_utf8(word).ok()?.parse().ok()
}

fn not_a(word: &[u8], kind: &str) -> String {
    format!("'{}' is not a {kind}", String::from_utf8_lossy(word))
}

/// The bytes of a binary array, taken in the order they are in the file.
enum Source<'a> {
    Raw(&'a [u8]),
    /// Base64: the text that is left, and the bytes of its last four
    /// characters that were not taken yet.
    Base64 {
        text: &'a [u8],
        left: Vec<u8>,
    },
}

impl<'a> Source<'a> {
    fn base64(text: &'a [u8]) -> Self {
        Source::Base64 {
            text,
            left: Vec::new(),
        }
    }

    /// The next `n` bytes.
    ///
    /// Base64 text is three bytes in every four characters. Where a
    /// writer ended one run of base64 and began another (VTK does after
    /// the sizes of a compressed array), the last four characters of the
    /// run are fewer bytes and end in `=`; the bytes after them follow
    /// on. White space between characters is passed over.
    fn take(&mut self, n: usize) -> Result<Vec<u8>, String> {
        match self {
            Source::Raw(bytes) => {
                if n > bytes.len() {
                    return Err(ends_early());
                }
                let (taken, rest) = bytes.split_at(n);
                *bytes = rest;
                Ok(taken.to_vec())
            }
            Source::Base64 { text, left } => {
                // A size the text cannot hold is refused before memory is
                // taken for it.
                if n.saturating_sub(left.len()) > text.len() / 4 * 3 {
                    return Err(ends_early());
                }
                let mut bytes = std::mem::take(left);
                while bytes.len() < n {
                    let (mut value, mut symbols) = (0u32, 0);
                    for k in 0..4 {
                        let symbol = loop {
                            let (&symbol, rest) = text.split_first().ok_or_else(ends_early)?;
                            *text = rest;
                            if !symbol.is_ascii_whitespace() {
                                break symbol;
                            }
                        };
                        let six = match symbol {
                            b'A'..=b'Z' => symbol - b'A',
                            b'a'..=b'z' => symbol - b'a' + 26,
                            b'0'..=b'9' => symbol - b'0' + 52,
                            b'+' => 62,
                            b'/' => 63,
                            b'=' if k >= 2 => {
                                value <<= 6;
                                continue;
                            }
                            _ => {
                                return Err(format!(
                                    "'{}' is not a character of base64",
                                    symbol.escape_ascii()
                                ));
                            }
                        };
                        if symbols != k {
                            return Err("base64 goes on after '='".into());
                        }
                        value = value << 6 | u32::from(six);
                        symbols += 1;
                    }
                    bytes.extend_from_slice(&value.to_be_bytes()[1..symbols]);
                }
                *left = bytes.split_off(n);
                Ok(bytes)
            }
        }
    }
}

/// Read the markup of a file: how its arrays are written, and the arrays
/// of its pieces.
fn scan(bytes: &[u8]) -> Result<(Encoding<'_>, Vec<Piece<'_>>), Error> {
    let mut scanner = Scanner { bytes, at: 0 };
    let mut encoding: Option<Encoding> = None;
    let mut pieces: Vec<Piece> = Vec::new();
    // The elements the scanner is in, from the outermost.
    let mut open: Vec<&str> = Vec::new();
    let mut ended = true;
    while let Some(markup) = scanner.next()? {
        let (name, attributes, empty) = match markup {
            Markup::Text(_) => continue,
            Markup::End(name) => {
                if open.pop() != Some(name) {
                    return Err(bad(format!("</{name}> ends no element that is open")));
                }
                continue;
            }
            Markup::Start {
                name,
                attributes,
                empty,
            } => (name, attributes, empty),
        };
        let attribute = |key: &str| {
            attributes
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.trim())
        };
        let count = |key: &str| match attribute(key) {
            None => Ok(0),
            Some(value) => value
                .parse::<usize>()
                .map_err(|_| bad(format!("{key}=\"{value}\" is not a count"))),
        };
        match (open.as_slice(), name) {
            ([], "VTKFile") => {
                if attribute("type") != Some("PolyData") {
                    return Err(bad(format!(
                        "a file of type '{}' is not read (only PolyData is)",
                        attribute("type").unwrap_or_default()
                    )));
                }
                encoding = Some(Encoding {
                    // A file that does not say is taken as little-endian,
                    // the order of the machines that write them.
                    big_endian: match attribute("byte_order") {
                        None | Some("LittleEndian") => false,
                        Some("BigEndian") => true,
                        Some(other) => return Err(bad(format!("unknown byte order '{other}'"))),
                    },
                    header: match attribute("header_type") {
                        None | Some("UInt32") => 4,
                        Some("UInt64") => 8,
                        Some(other) => return Err(bad(format!("unknown header type '{other}'"))),
                    },
                    compressor: attribute("compressor").filter(|name| !name.is_empty()),
                    appended: None,
                });
            }
            ([], _) => return Err(bad("not a VTK XML file")),
            (["VTKFile", "PolyData"], "Piece") => pieces.push(Piece {
                points: count("NumberOfPoints")?,
                polys: Cells {
                    count: count("NumberOfPolys")?,
                    ..Cells::default()
                },
                strips: Cells {
                    count: count("NumberOfStrips")?,
                    ..Cells::default()
                },
                ..Piece::default()
            }),
            (["VTKFile", "PolyData", "Piece", group], "DataArray") => {
                let piece = pieces.last_mut().expect("a piece is open");
                let place = match (*group, attribute("Name").unwrap_or_default()) {
                    ("Points", _) => Some((&mut piece.coordinates, "the points")),
                    ("Polys", "connectivity") => {
                        Some((&mut piece.polys.connectivity, "the connectivity of Polys"))
                    }
                    ("Polys", "offsets") => {
                        Some((&mut piece.polys.offsets, "the offsets of Polys"))
                    }
                    ("Strips", "connectivity") => {
                        Some((&mut piece.strips.connectivity, "the connectivity of Strips"))
                    }
                    ("Strips", "offsets") => {
                        Some((&mut piece.strips.offsets, "the offsets of Strips"))
                    }
                    _ => None,
                };
                if let Some((place, what)) = place {
                    let wrong = |why: String| bad(format!("{what}: {why}"));
                    let kind = attribute("type").unwrap_or_default();
                    let kind = Number::named(kind)
                        .ok_or_else(|| wrong(format!("unknown number type '{kind}'")))?;
                    if what == "the points"
                        && attribute("NumberOfComponents").is_some_and(|n| n != "3")
                    {
                        return Err(wrong("a point does not have 3 coordinates".into()));
                    }
                    let format = attribute("format").unwrap_or_default();
                    let offset = match attribute("offset") {
                        Some(offset) if format == "appended" => {
                            Some(offset.parse::<usize>().map_err(|_| {
                                wrong(format!("offset=\"{offset}\" is not a count"))
                            })?)
                        }
                        _ => None,
                    };
                    let text = if empty { &[][..] } else { scanner.text()? };
                    let data = match (format, offset) {
                        ("ascii", _) => Data::Ascii(text),
                        ("binary", _) => Data::Inline(text),
                        ("appended", Some(offset)) => Data::Appended(offset),
                        ("appended", None) => {
                            return Err(wrong("appended, without an offset".into()));
                        }
                        _ => return Err(wrong(format!("unknown format '{format}'"))),
                    };
                    *place = Some(Array { what, kind, data });
                    // The scanner has passed the end of the element.
                    continue;
                }
            }
            (["VTKFile"], "AppendedData") => {
                let data = if empty { &[][..] } else { scanner.appended()? };
                let appended = match attribute("encoding") {
                    None | Some("base64") => {
                        let end = data.iter().position(|&b| b == b'<');
                        Appended::Base64(&data[..end.unwrap_or(data.len())])
                    }
                    // Raw bytes may have any value, also those of markup:
                    // the last end tag of the file is the end of them.
                    Some("raw") => {
                        let tag = b"</AppendedData>";
                        let end = data.windows(tag.len()).rposition(|w| w == tag);
                        Appended::Raw(&data[..end.unwrap_or(data.len())])
                    }
                    Some(other) => {
                        return Err(bad(format!(
                            "unknown encoding '{other}' of the appended data"
                        )));
                    }
                };
                if let Some(encoding) = &mut encoding {
                    encoding.appended = Some(appended);
                }
                // Nothing that is read follows the appended data.
                ended = false;
                break;
            }
            _ => {}
        }
        if !empty {
            open.push(name);
        }
    }
    if ended && !open.is_empty() {
        return Err(bad("the file ends early"));
    }
    let encoding = encoding.ok_or_else(|| bad("not a VTK XML file"))?;
    if pieces.is_empty() {
        return Err(bad("the file has no piece"));
    }
    Ok((encoding, pieces))
}

/// One thing of the markup of a file.
enum Markup<'a> {
    /// A start tag with its attributes; `empty` if it is the whole
    /// element (`<a/>`).
    Start {
        name: &'a str,
        attributes: Vec<(&'a str, &'a str)>,
        empty: bool,
    },
    /// An end tag.
    End(&'a str),
    /// What is between two tags.
    Text(&'a [u8]),
}

/// Goes through the markup of a file from its beginning.
struct Scanner<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Scanner<'a> {
    /// The next tag or text. Declarations, comments and processing
    /// instructions are passed over.
    fn next(&mut self) -> Result<Option<Markup<'a>>, Error> {
        loop {
            let rest = &self.bytes[self.at..];
            if rest.is_empty() {
                return Ok(None);
            }
            if rest[0] != b'<' {
                let end = rest.iter().position(|&b| b == b'<').unwrap_or(rest.len());
                self.at += end;
                return Ok(Some(Markup::Text(&rest[..end])));
            }
            let passed_over: Option<&[u8]> = if rest.starts_with(b"<!--") {
                Some(b"-->")
            } else if rest.starts_with(b"<?") {
                Some(b"?>")
            } else if rest.starts_with(b"<!") {
                Some(b">")
            } else {
                None
            };
            if let Some(end) = passed_over {
                let length = rest
                    .windows(end.len())
                    .position(|w| w == end)
                    .ok_or_else(|| bad("the file ends early"))?;
                self.at += length + end.len();
                continue;
            }
            if rest.starts_with(b"</") {
                let end = rest
                    .iter()
                    .position(|&b| b == b'>')
                    .ok_or_else(|| bad("the file ends early"))?;
                self.at += end + 1;
                return Ok(Some(Markup::End(tag_text(&rest[2..end])?.trim())));
            }
            return self.start().map(Some);
        }
    }

    /// The start tag at the scanner.
    fn start(&mut self) -> Result<Markup<'a>, Error> {
        let bytes = self.bytes;
        let early = || bad("the file ends early");
        // The first place from `at` on that has one of the bytes `stop`
        // tells of.
        let find = |at: usize, stop: &dyn Fn(u8) -> bool| {
            bytes[at..]
                .iter()
                .position(|&b| stop(b))
                .map(|length| at + length)
                .ok_or_else(early)
        };
        let mut at = self.at + 1;
        let end = find(at, &|b| b.is_ascii_whitespace() || b == b'/' || b == b'>')?;
        let name = tag_text(&bytes[at..end])?;
        let malformed = || bad(format!("the tag <{name}> cannot be read"));
        at = end;
        let mut attributes = Vec::new();
        loop {
            at = find(at, &|b| !b.is_ascii_whitespace())?;
            match bytes[at] {
                b'>' => {
                    self.at = at + 1;
                    return Ok(Markup::Start {
                        name,
                        attributes,
                        empty: false,
                    });
                }
                b'/' => {
                    if bytes.get(at + 1) != Some(&b'>') {
                        return Err(malformed());
                    }
                    self.at = at + 2;
                    return Ok(Markup::Start {
                        name,
                        attributes,
                        empty: true,
                    });
                }
                _ => {
                    let equals = find(at, &|b| matches!(b, b'=' | b'<' | b'>'))?;
                    if bytes[equals] != b'=' {
                        return Err(malformed());
                    }
                    let key = tag_text(&bytes[at..equals])?.trim();
                    let quote = find(equals + 1, &|b| !b.is_ascii_whitespace())?;
                    if !matches!(bytes[quote], b'"' | b'\'') {
                        return Err(malformed());
                    }
                    let end = find(quote + 1, &|b| b == bytes[quote])?;
                    attributes.push((key, tag_text(&bytes[quote + 1..end])?));
                    at = end + 1;
                }
            }
        }
    }

    /// The text of the element whose start tag was read last: the first
    /// text in it that is not blank. The scanner goes on to after its end
    /// tag; the elements in it are passed over (VTK writes the range of
    /// an array as elements after its numbers).
    fn text(&mut self) -> Result<&'a [u8], Error> {
        let mut depth = 0;
        let mut found: &[u8] = &[];
        loop {
            match self.next()?.ok_or_else(|| bad("the file ends early"))? {
                Markup::Start { empty, .. } => depth += usize::from(!empty),
                Markup::End(_) if depth == 0 => return Ok(found),
                Markup::End(_) => depth -= 1,
                Markup::Text(text) => {
                    if depth == 0 && found.is_empty() && !text.trim_ascii().is_empty() {
                        found = text;
                    }
                }
            }
        }
    }

    /// What follows the start tag of the appended data, read last, to the
    /// end of the file: the data begins after a `_`.
    fn appended(&mut self) -> Result<&'a [u8], Error> {
        let rest = self.bytes[self.at..].trim_ascii_start();
        match rest.split_first() {
            Some((b'_', data)) => Ok(data),
            _ => Err(bad("the appended data does not begin with '_'")),
        }
    }
}

/// A name or a value in a tag, which is text.
fn tag_text(bytes: &[u8]) -> Result<&str, Error> {
    std::str::from_utf8(bytes).map_err(|_| bad("a tag is not text"))
}

#[cfg(test)]
mod tests {
    use miniz_oxide::deflate::compress_to_vec_zlib;

    use super::*;

    /// The points and cells of a piece of a test file.
    #[derive(Clone, Default)]
    struct Shape {
        points: Vec<Vec3>,
        polys: Vec<Vec<i64>>,
        strips: Vec<Vec<i64>>,
    }

    /// How a test file is written.
    #[derive(Clone, Copy)]
    struct Written {
        /// "ascii", "binary" or "appended".
        format: &'static str,
        /// The appended data as raw bytes, not base64.
        raw: bool,
        /// Sizes before the data of `UInt64`, not `UInt32`.
        wide: bool,
        big_endian: bool,
        /// Compressed, in blocks of this many bytes.
        block: Option<usize>,
        reals: &'static str,
        whole: &'static str,
    }

    const ASCII: Written = Written {
        format: "ascii",
        raw: false,
        wide: false,
        big_endian: false,
        block: None,
        reals: "Float32",
        whole: "Int64",
    };
    const INLINE: Written = Written {
        format: "binary",
        ..ASCII
    };
    const APPENDED: Written = Written {
        format: "appended",
        ..ASCII
    };
    const RAW: Written = Written {
        raw: true,
        ..APPENDED
    };

    fn tetrahedron() -> Shape {
        Shape {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -0.5],
            ],
            polys: vec![vec![0, 1, 2], vec![0, 3, 1], vec![0, 2, 3], vec![1, 3, 2]],
            strips: Vec::new(),
        }
    }

    /// The triangles of a shape that has no other polygons, as they are
    /// read.
    fn triangles(shape: &Shape) -> TriMesh {
        TriMesh {
            points: shape.points.clone(),
            triangles: shape
                .polys
                .iter()
                .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                .collect(),
        }
    }

    fn base64(bytes: &[u8]) -> Vec<u8> {
        const SYMBOLS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut text = Vec::new();
        for chunk in bytes.chunks(3) {
            let mut three = [0; 3];
            three[..chunk.len()].copy_from_slice(chunk);
            let value = u32::from_be_bytes([0, three[0], three[1], three[2]]);
            for k in 0..4 {
                text.push(if k <= chunk.len() {
                    SYMBOLS[(value >> (18 - 6 * k)) as usize & 63]
                } else {
                    b'='
                });
            }
        }
        text
    }

    /// The bytes of numbers of a type of the file.
    fn bytes_of(values: &[f64], kind: &str, big_endian: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &v in values {
            let mut number = match kind {
                "Float32" => (v as f32).to_le_bytes().to_vec(),
                "Float64" => v.to_le_bytes().to_vec(),
                "Int8" => (v as i8).to_le_bytes().to_vec(),
                "UInt8" => (v as u8).to_le_bytes().to_vec(),
                "Int16" => (v as i16).to_le_bytes().to_vec(),
                "UInt16" => (v as u16).to_le_bytes().to_vec(),
                "Int32" => (v as i32).to_le_bytes().to_vec(),
                "UInt32" => (v as u32).to_le_bytes().to_vec(),
                "Int64" => (v as i64).to_le_bytes().to_vec(),
                "UInt64" => (v as u64).to_le_bytes().to_vec(),
                other => panic!("no type {other}"),
            };
            if big_endian {
                number.reverse();
            }
            bytes.extend(number);
        }
        bytes
    }

    /// A binary array of `data`, as the runs of bytes that VTK makes
    /// base64 of one by one: without a compressor one run, with one the
    /// sizes and then the blocks.
    fn binary(w: Written, data: &[u8]) -> Vec<Vec<u8>> {
        let size = |n: usize| {
            let kind = if w.wide { "UInt64" } else { "UInt32" };
            bytes_of(&[n as f64], kind, w.big_endian)
        };
        let Some(block) = w.block else {
            return vec![[size(data.len()), data.to_vec()].concat()];
        };
        let blocks: Vec<Vec<u8>> = data
            .chunks(block)
            .map(|block| compress_to_vec_zlib(block, 6))
            .collect();
        let mut sizes = [size(blocks.len()), size(block), size(data.len() % block)].concat();
        for block in &blocks {
            sizes.extend(size(block.len()));
        }
        vec![sizes, blocks.concat()]
    }

    /// A `DataArray` element. What it has in the appended data is added
    /// to `appended`.
    fn array(w: Written, name: &str, kind: &str, values: &[f64], appended: &mut Vec<u8>) -> String {
        let start = format!(
            "<DataArray type=\"{kind}\" Name=\"{name}\" format=\"{}\"",
            w.format
        );
        if w.format == "ascii" {
            let words: Vec<String> = values.iter().map(f64::to_string).collect();
            return format!("{start}>\n  {}\n</DataArray>\n", words.join(" "));
        }
        let runs = binary(w, &bytes_of(values, kind, w.big_endian));
        let data: Vec<u8> = if w.format == "appended" && w.raw {
            runs.concat()
        } else {
            runs.iter().flat_map(|run| base64(run)).collect()
        };
        if w.format == "appended" {
            let offset = appended.len();
            appended.extend(data);
            format!("{start} offset=\"{offset}\"/>\n")
        } else {
            let text = String::from_utf8(data).unwrap();
            format!("{start}>\n  {text}\n</DataArray>\n")
        }
    }

    /// A file of these pieces.
    fn file(pieces: &[Shape], w: Written) -> Vec<u8> {
        let mut appended = Vec::new();
        let mut text = format!(
            "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"1.0\" \
             byte_order=\"{}\" header_type=\"{}\"{}>\n<PolyData>\n",
            if w.big_endian {
                "BigEndian"
            } else {
                "LittleEndian"
            },
            if w.wide { "UInt64" } else { "UInt32" },
            if w.block.is_some() {
                " compressor=\"vtkZLibDataCompressor\""
            } else {
                ""
            },
        );
        for piece in pieces {
            text += &format!(
                "<Piece NumberOfPoints=\"{}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" \
                 NumberOfStrips=\"{}\" NumberOfPolys=\"{}\">\n<Points>\n",
                piece.points.len(),
                piece.strips.len(),
                piece.polys.len()
            );
            let coordinates: Vec<f64> = piece.points.iter().flatten().copied().collect();
            text += &array(w, "Points", w.reals, &coordinates, &mut appended);
            text += "</Points>\n";
            for (name, cells) in [("Strips", &piece.strips), ("Polys", &piece.polys)] {
                let connectivity: Vec<f64> = cells.iter().flatten().map(|&v| v as f64).collect();
                let mut end = 0;
                let offsets: Vec<f64> = cells
                    .iter()
                    .map(|cell| {
                        end += cell.len();
                        end as f64
                    })
                    .collect();
                text += &format!("<{name}>\n");
                text += &array(w, "connectivity", w.whole, &connectivity, &mut appended);
                text += &array(w, "offsets", w.whole, &offsets, &mut appended);
                text += &format!("</{name}>\n");
            }
            text += "</Piece>\n";
        }
        text += "</PolyData>\n";
        let mut bytes = text.into_bytes();
        if w.format == "appended" {
            let encoding = if w.raw { "raw" } else { "base64" };
            bytes.extend(format!("<AppendedData encoding=\"{encoding}\">\n  _").bytes());
            bytes.extend(appended);
            bytes.extend(b"\n</AppendedData>\n");
        }
        bytes.extend(b"</VTKFile>\n");
        bytes
    }

    /// What reading these bytes says is wrong.
    fn refused(bytes: &[u8]) -> String {
        match read_vtp(bytes) {
            Err(Error::Format(what)) => what,
            other => panic!("not refused as a file that cannot be read: {other:?}"),
        }
    }

    #[test]
    fn a_tetrahedron_as_text_is_read() {
        let shape = tetrahedron();
        let (mesh, quads) = read_vtp(&file(std::slice::from_ref(&shape), ASCII)).unwrap();
        assert_eq!(mesh, triangles(&shape));
        assert!(quads.corners.is_empty());
    }

    #[test]
    fn base64_in_the_elements_is_read() {
        let shape = tetrahedron();
        let bytes = file(std::slice::from_ref(&shape), INLINE);
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .contains("\n  MAAAAAAA")
        );
        assert_eq!(read_vtp(&bytes).unwrap().0, triangles(&shape));
    }

    #[test]
    fn appended_base64_is_read() {
        let shape = tetrahedron();
        let bytes = file(std::slice::from_ref(&shape), APPENDED);
        assert!(std::str::from_utf8(&bytes).unwrap().contains("_MAAAAAAA"));
        assert_eq!(read_vtp(&bytes).unwrap().0, triangles(&shape));
    }

    #[test]
    fn appended_raw_bytes_are_read() {
        let shape = tetrahedron();
        let bytes = file(std::slice::from_ref(&shape), RAW);
        // The file is not text.
        assert!(std::str::from_utf8(&bytes).is_err());
        assert_eq!(read_vtp(&bytes).unwrap().0, triangles(&shape));
    }

    #[test]
    fn compressed_arrays_are_read() {
        let shape = tetrahedron();
        // Blocks of 16 bytes: the points are three blocks, the
        // connectivity six; of 36, the last block of each is smaller; of
        // 4096, each array is one block.
        for block in [16, 36, 4096] {
            for written in [INLINE, APPENDED, RAW] {
                let written = Written {
                    block: Some(block),
                    ..written
                };
                let bytes = file(std::slice::from_ref(&shape), written);
                assert_eq!(
                    read_vtp(&bytes).unwrap().0,
                    triangles(&shape),
                    "{} raw {} block {block}",
                    written.format,
                    written.raw
                );
            }
        }
    }

    #[test]
    fn sizes_of_64_bits_big_endian_numbers_and_every_number_type_are_read() {
        let shape = tetrahedron();
        let types = [
            ("Float32", "Int64"),
            ("Float64", "Int32"),
            ("Float64", "UInt64"),
            ("Float32", "UInt32"),
            ("Float64", "Int16"),
            ("Float32", "UInt16"),
            ("Float64", "Int8"),
            ("Float32", "UInt8"),
        ];
        for written in [ASCII, INLINE, APPENDED, RAW] {
            for (wide, big_endian) in [(true, false), (false, true), (true, true)] {
                for block in [None, Some(20)] {
                    for (reals, whole) in types {
                        let written = Written {
                            wide,
                            big_endian,
                            block,
                            reals,
                            whole,
                            ..written
                        };
                        let bytes = file(std::slice::from_ref(&shape), written);
                        assert_eq!(
                            read_vtp(&bytes).unwrap().0,
                            triangles(&shape),
                            "{} raw {} wide {wide} big-endian {big_endian} block {block:?} \
                             {reals} {whole}",
                            written.format,
                            written.raw
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_quadrilateral_is_kept_with_its_two_triangles() {
        let shape = Shape {
            points: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            polys: vec![vec![0, 1, 2, 3], vec![0, 4, 1]],
            strips: Vec::new(),
        };
        for written in [ASCII, INLINE, RAW] {
            let (mesh, quads) = read_vtp(&file(std::slice::from_ref(&shape), written)).unwrap();
            assert_eq!(mesh.points, shape.points);
            // Split along the shorter diagonal, from point 0 to point 2.
            assert_eq!(mesh.triangles, [[0, 1, 2], [0, 2, 3], [0, 4, 1]]);
            assert_eq!(quads.corners, [[0, 1, 2, 3]]);
            assert_eq!(quads.triangles, [[0, 1]]);
        }
    }

    #[test]
    fn the_pieces_of_a_file_are_one_surface() {
        let first = tetrahedron();
        let second = Shape {
            points: vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]],
            polys: vec![vec![2, 0, 1]],
            strips: Vec::new(),
        };
        let mut expected = triangles(&first);
        expected.points.extend(&second.points);
        expected.triangles.push([6, 4, 5]);
        for written in [ASCII, INLINE, APPENDED, RAW] {
            let bytes = file(&[first.clone(), second.clone()], written);
            assert_eq!(read_vtp(&bytes).unwrap().0, expected, "{}", written.format);
        }
    }

    #[test]
    fn a_strip_is_its_triangles_and_vertices_and_lines_are_left_out() {
        let text = r#"<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <!-- A strip of three triangles after one polygon. -->
  <PolyData>
    <Piece NumberOfPoints="5" NumberOfVerts="2" NumberOfLines="1" NumberOfStrips="1" NumberOfPolys="1">
      <PointData Scalars="height">
        <DataArray type="Float32" Name="height" format="ascii">0 0 1 1 2</DataArray>
      </PointData>
      <Points>
        <DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">
          0 0 0  1 0 0  0 1 0  1 1 0  0 2e0 0
        </DataArray>
      </Points>
      <Verts>
        <DataArray type="Int64" Name="connectivity" format="ascii">0 4</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">1 2</DataArray>
      </Verts>
      <Lines>
        <DataArray type="Int64" Name="connectivity" format="ascii">0 1 3</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">3</DataArray>
      </Lines>
      <Strips>
        <DataArray type='Int64' Name='connectivity' format='ascii'>0 1 2 3 4</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">5</DataArray>
      </Strips>
      <Polys>
        <DataArray type="Int64" Name="connectivity" format="ascii">0 2 1</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">3</DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
"#;
        let (mesh, quads) = read_vtp(text.as_bytes()).unwrap();
        assert_eq!(mesh.points.len(), 5);
        assert_eq!(mesh.points[4], [0.0, 2.0, 0.0]);
        // The polygon, then the strip, its second triangle with two
        // points swapped: all three turn the same way.
        assert_eq!(mesh.triangles, [[0, 2, 1], [0, 1, 2], [2, 1, 3], [2, 3, 4]]);
        assert!(quads.corners.is_empty());
        // The strips of a file written as binary are read too.
        let shape = Shape {
            points: mesh.points.clone(),
            polys: vec![vec![0, 2, 1]],
            strips: vec![vec![0, 1, 2, 3, 4]],
        };
        for written in [INLINE, RAW] {
            let bytes = file(std::slice::from_ref(&shape), written);
            assert_eq!(read_vtp(&bytes).unwrap().0, mesh);
        }
    }

    #[test]
    fn a_file_as_vtk_writes_it_is_read() {
        // Written by VTK 9.4, compressed: the sizes of an array are a run
        // of base64 of their own, an array without numbers has sizes
        // only, and the range of the points follows their numbers as
        // elements.
        let text = r#"<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">
  <PolyData>
    <Piece NumberOfPoints="4" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="4">
      <PointData>
      </PointData>
      <CellData>
      </CellData>
      <Points>
        <DataArray type="Float32" Name="Points" NumberOfComponents="3" format="binary" RangeMin="0" RangeMax="1">
          AQAAAACAAAAwAAAAEQAAAA==eF5jYEAGDfYoXCx8ACe9Aj4=
          <InformationKey name="L2_NORM_RANGE" location="vtkDataArray" length="2">
            <Value index="0">
              0
            </Value>
            <Value index="1">
              1
            </Value>
          </InformationKey>
        </DataArray>
      </Points>
      <Verts>
        <DataArray type="Int64" Name="connectivity" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
      </Verts>
      <Lines>
        <DataArray type="Int64" Name="connectivity" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
      </Lines>
      <Strips>
        <DataArray type="Int64" Name="connectivity" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="binary" RangeMin="1e+299" RangeMax="-1e+299">
          AAAAAACAAAAAAAAA
        </DataArray>
      </Strips>
      <Polys>
        <DataArray type="Int64" Name="connectivity" format="binary" RangeMin="0" RangeMax="3">
          AQAAAACAAABgAAAAHgAAAA==eF5jYIAAJijNyIAKYHxmNHEYH10fjA+TBwADUAAT
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="binary" RangeMin="3" RangeMax="12">
          AQAAAACAAAAgAAAAEwAAAA==eF5jZoAANijNCaV5oDQAAgAAHw==
        </DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
"#;
        let (mesh, _) = read_vtp(text.as_bytes()).unwrap();
        assert_eq!(
            mesh.points,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ]
        );
        assert_eq!(mesh.triangles, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
    }

    #[test]
    fn the_size_of_an_array_may_be_a_run_of_base64_of_its_own() {
        // Some writers make base64 of the size and of the numbers
        // apart: the size then ends in '='.
        let shape = tetrahedron();
        let points: Vec<f64> = shape.points.iter().flatten().copied().collect();
        let run = &binary(INLINE, &bytes_of(&points, "Float32", false))[0];
        let joined = String::from_utf8(base64(run)).unwrap();
        let apart = String::from_utf8([base64(&run[..4]), base64(&run[4..])].concat()).unwrap();
        assert!(apart.starts_with("MAAAAA==AAAA"));
        let text = String::from_utf8(file(std::slice::from_ref(&shape), INLINE)).unwrap();
        assert!(text.contains(&joined));
        let text = text.replace(&joined, &apart);
        assert_eq!(read_vtp(text.as_bytes()).unwrap().0, triangles(&shape));
    }

    #[test]
    fn a_damaged_file_is_refused_or_read_and_nothing_else() {
        // Every file cut off at every length, and with every byte in
        // turn changed to bytes that markup, base64 and sizes take
        // differently: reading must come back, with a surface or with
        // what is wrong.
        let shape = Shape {
            strips: vec![vec![0, 1, 2, 3]],
            ..tetrahedron()
        };
        let compressed = |written| Written {
            block: Some(20),
            wide: true,
            ..written
        };
        for written in [
            ASCII,
            INLINE,
            APPENDED,
            RAW,
            compressed(INLINE),
            compressed(RAW),
        ] {
            let bytes = file(std::slice::from_ref(&shape), written);
            assert!(read_vtp(&bytes).is_ok());
            for length in 0..bytes.len() {
                let _ = read_vtp(&bytes[..length]);
            }
            let mut damaged = bytes.clone();
            for at in 0..bytes.len() {
                for byte in [0, 0xff, b'<', b'>', b'"', b'=', b'/', b'A', b'9', b' '] {
                    damaged[at] = byte;
                    let _ = read_vtp(&damaged);
                }
                damaged[at] = bytes[at];
            }
        }
    }

    #[test]
    fn what_is_wrong_with_a_file_is_told() {
        let shape = tetrahedron();
        let one = std::slice::from_ref(&shape);
        let text = |written| String::from_utf8(file(one, written)).unwrap();

        assert_eq!(refused(b""), "VTP: not a VTK XML file");
        assert_eq!(refused(b"solid tetra\n"), "VTP: not a VTK XML file");
        assert_eq!(refused(b"<html></html>"), "VTP: not a VTK XML file");
        assert_eq!(
            refused(
                text(ASCII)
                    .replace("PolyData", "UnstructuredGrid")
                    .as_bytes()
            ),
            "VTP: a file of type 'UnstructuredGrid' is not read (only PolyData is)"
        );
        assert_eq!(
            refused(b"<VTKFile type=\"PolyData\"><PolyData></PolyData></VTKFile>"),
            "VTP: the file has no piece"
        );

        // A file cut off: in its markup, in its text, in its base64 and
        // in its raw bytes.
        let ascii = file(one, ASCII);
        for length in [30, 120, 250, ascii.len() - 15] {
            assert_eq!(refused(&ascii[..length]), "VTP: the file ends early");
        }
        let inline = text(INLINE);
        let cut = inline.replace("AAAAAAAAvw==", "");
        assert_ne!(cut, inline);
        assert_eq!(
            refused(cut.as_bytes()),
            "VTP: the points: the data ends early"
        );
        let raw = file(one, RAW);
        assert_eq!(
            refused(&raw[..raw.len() - 60]),
            "VTP: the offsets of Polys: the data ends early"
        );
        let appended = text(APPENDED);
        assert_eq!(
            refused(
                appended
                    .replace("offset=\"88\"", "offset=\"6800\"")
                    .as_bytes()
            ),
            "VTP: the connectivity of Polys: its offset 6800 is past the end of the appended data"
        );
        let end = appended.find("<AppendedData").unwrap();
        assert_eq!(
            refused(&appended.as_bytes()[..end]),
            "VTP: the file ends early"
        );
        let without = format!("{}</VTKFile>", &appended[..end]);
        assert_eq!(
            refused(without.as_bytes()),
            "VTP: the points: the file has no appended data"
        );
        assert_eq!(
            refused(appended.replace("  _MAAA", "  MAAA").as_bytes()),
            "VTP: the appended data does not begin with '_'"
        );

        // A size that the file cannot hold takes no memory.
        for written in [INLINE, RAW] {
            let written = Written {
                wide: true,
                reals: "Float64",
                ..written
            };
            let mut bytes = file(one, written);
            // The size of the points, with the first byte of them, which
            // makes whole characters of base64.
            let size = |size: f64| {
                let mut size = bytes_of(&[size], "UInt64", false);
                size.push(0);
                if written.raw { size } else { base64(&size) }
            };
            let (true_size, lie) = (size(96.0), size(1e18));
            let at = bytes
                .windows(true_size.len())
                .position(|w| w == true_size)
                .unwrap();
            bytes[at..at + lie.len()].copy_from_slice(&lie);
            assert_eq!(refused(&bytes), "VTP: the points: the data ends early");
        }

        // Numbers that are not those of the piece.
        let mut wrong = shape.clone();
        wrong.polys[3] = vec![1, 3, 4];
        for written in [ASCII, INLINE, RAW] {
            assert_eq!(
                refused(&file(std::slice::from_ref(&wrong), written)),
                "VTP: Polys: there is no point 4"
            );
        }
        wrong.polys[3] = vec![1, -3, 2];
        assert_eq!(
            refused(&file(std::slice::from_ref(&wrong), ASCII)),
            "VTP: the connectivity of Polys: '-3' is not a whole number, 0 or more"
        );
        assert_eq!(
            refused(&file(std::slice::from_ref(&wrong), INLINE)),
            "VTP: the connectivity of Polys: -3 is negative"
        );
        let ascii = text(ASCII);
        assert_eq!(
            refused(ascii.replace("3 6 9 12", "3 6 9 13").as_bytes()),
            "VTP: the offset 13 of Polys is not in its connectivity, after the one before"
        );
        assert_eq!(
            refused(ascii.replace("3 6 9 12", "3 9 6 12").as_bytes()),
            "VTP: the offset 6 of Polys is not in its connectivity, after the one before"
        );
        assert_eq!(
            refused(ascii.replace("3 6 9 12", "3 6 9").as_bytes()),
            "VTP: Polys has 3 offsets for 4 cells"
        );
        assert_eq!(
            refused(ascii.replace("0 0 -0.5", "0 0").as_bytes()),
            "VTP: a piece of 4 points has 11 coordinates"
        );
        assert_eq!(
            refused(ascii.replace("0 0 -0.5", "0 0 x").as_bytes()),
            "VTP: the points: 'x' is not a number"
        );
        assert_eq!(
            refused(ascii.replace("\"Float32\"", "\"String\"").as_bytes()),
            "VTP: the points: unknown number type 'String'"
        );
        let mut pentagon = shape.clone();
        pentagon.polys.push(vec![0, 1, 2, 3, 0]);
        assert_eq!(
            refused(&file(&[pentagon], INLINE)),
            "VTP: a polygon of 5 points is not read (only triangles and quadrilaterals are)"
        );
        let mut strip = shape.clone();
        strip.strips.push(vec![0, 1]);
        assert_eq!(
            refused(&file(&[strip], ASCII)),
            "VTP: a triangle strip of 2 points has no triangle"
        );

        // Compressed arrays: a compressor that is not read, and blocks
        // that are not what the file says.
        let compressed = Written {
            block: Some(4096),
            ..INLINE
        };
        let zlib = text(compressed);
        assert_eq!(
            refused(zlib.replace("vtkZLib", "vtkLZ4").as_bytes()),
            "VTP: the points: the compressor 'vtkLZ4DataCompressor' is not read (only \
             vtkZLibDataCompressor is)"
        );
        let points: Vec<f64> = shape.points.iter().flatten().copied().collect();
        let runs = binary(compressed, &bytes_of(&points, "Float32", false));
        let sizes = String::from_utf8(base64(&runs[0])).unwrap();
        let block = zlib.find(&sizes).unwrap() + sizes.len();
        let mut broken = zlib.clone().into_bytes();
        broken[block + 8] = if broken[block + 8] == b'A' {
            b'B'
        } else {
            b'A'
        };
        assert_eq!(
            refused(&broken),
            "VTP: the points: a compressed block cannot be expanded"
        );
        // The last block, the only one, has 48 bytes; the file says 47,
        // then 49.
        let said = |size: u32| {
            let mut run = runs[0].clone();
            run[8..12].copy_from_slice(&size.to_le_bytes());
            zlib.replace(&sizes, &String::from_utf8(base64(&run)).unwrap())
        };
        assert_eq!(
            refused(said(47).as_bytes()),
            "VTP: the points: a compressed block cannot be expanded"
        );
        assert_eq!(
            refused(said(49).as_bytes()),
            "VTP: the points: a compressed block has 48 bytes, not 49"
        );
        assert_eq!(
            refused(text(INLINE).replace("MAAAAAAA", "MAAA*AAA").as_bytes()),
            "VTP: the points: '*' is not a character of base64"
        );
    }
}
