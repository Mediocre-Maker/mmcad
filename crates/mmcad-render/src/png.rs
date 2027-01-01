//! Reader for label pictures: PNG files in which every pixel has the exact colour of its region.

use mmcad_core::{import::inflate, render::crc32};
use std::collections::BTreeMap;

pub const MAX_SIZE: usize = 4096;
const MAX_BYTES: usize = 64 * 1024 * 1024;

/// A colour, or `None` for a fully transparent pixel.
pub type Colour = Option<[u8; 3]>;

pub struct Picture {
    pub width: usize,
    pub height: usize,
    /// Position in `colours` of each pixel, row by row from the top.
    pub pixels: Vec<u32>,
    /// Every colour of the picture and where it is first seen.
    pub colours: Vec<(Colour, usize)>,
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// The checksum at the end of zlib data (RFC 1950).
fn adler32(data: &[u8]) -> u32 {
    let (a, b) = data.iter().fold((1u32, 0u32), |(a, b), &v| {
        let a = (a + v as u32) % 65521;
        (a, (b + a) % 65521)
    });
    b << 16 | a
}

/// Undo the filter of one row. `prev` is the finished row above, `bpp` the bytes per pixel.
fn unfilter(kind: u8, row: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), String> {
    for i in 0..row.len() {
        let (up, left) = (prev[i], if i >= bpp { row[i - bpp] } else { 0 });
        let guess = match kind {
            0 => return Ok(()),
            1 => left,
            2 => up,
            3 => ((left as u16 + up as u16) / 2) as u8,
            4 => {
                let corner = if i >= bpp { prev[i - bpp] } else { 0 };
                let (a, b, c) = (left as i16, up as i16, corner as i16);
                let (da, db, dc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                if da <= db && da <= dc {
                    left
                } else if db <= dc {
                    up
                } else {
                    corner
                }
            }
            _ => return Err("unknown row filter".into()),
        };
        row[i] = row[i].wrapping_add(guess);
    }
    Ok(())
}

/// Unpacked samples of a picture, without the row filters.
struct Raw {
    width: usize,
    height: usize,
    channels: usize,
    depth: usize,
    kind: u8,
    row_len: usize,
    rows: Vec<u8>,
    palette: Vec<u8>,
    clear: Vec<u8>,
}

impl Raw {
    /// Colour and alpha of one pixel.
    fn pixel(&self, x: usize, y: usize) -> Result<([u8; 3], u8), String> {
        let (depth, row) = (self.depth, &self.rows[y * self.row_len..]);
        let sample = |c: usize| match depth {
            8 => row[x * self.channels + c],
            _ => (row[x * depth / 8] >> (8 - depth - x * depth % 8)) & ((1 << depth) - 1),
        };
        Ok(match self.kind {
            0 => ([(sample(0) as usize * 255 / ((1 << depth) - 1)) as u8; 3], 255),
            2 => ([sample(0), sample(1), sample(2)], 255),
            3 => {
                let i = sample(0) as usize;
                let c = self.palette.get(i * 3..i * 3 + 3).ok_or("a pixel is outside the palette")?;
                ([c[0], c[1], c[2]], self.clear.get(i).copied().unwrap_or(255))
            }
            4 => ([sample(0); 3], sample(1)),
            _ => ([sample(0), sample(1), sample(2)], sample(3)),
        })
    }
}

/// A colour picture for texturing. Alpha is ignored.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<[u8; 3]>,
}

/// Width and height, without decoding the picture.
pub fn size(bytes: &[u8]) -> Result<(usize, usize), String> {
    match bytes.get(..24) {
        Some(head) if head.starts_with(b"\x89PNG\r\n\x1a\n") && &head[12..16] == b"IHDR" => Ok((be_u32(&head[16..]) as usize, be_u32(&head[20..]) as usize)),
        _ => Err("not a PNG file".into()),
    }
}

pub fn read_rgb(bytes: &[u8]) -> Result<Image, String> {
    let raw = decode(bytes)?;
    let mut rgb = Vec::with_capacity(raw.width * raw.height);
    for y in 0..raw.height {
        if matches!((raw.kind, raw.depth), (2 | 6, 8)) {
            let row = &raw.rows[y * raw.row_len..(y + 1) * raw.row_len];
            rgb.extend(row.chunks_exact(raw.channels).map(|c| [c[0], c[1], c[2]]));
        } else {
            for x in 0..raw.width {
                rgb.push(raw.pixel(x, y)?.0);
            }
        }
    }
    Ok(Image { width: raw.width, height: raw.height, rgb })
}

fn decode(bytes: &[u8]) -> Result<Raw, String> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("not a PNG file".into());
    }
    if bytes.len() > MAX_BYTES {
        return Err(format!("file exceeds {MAX_BYTES} bytes"));
    }
    let (mut head, mut palette, mut clear, mut data) = (None, &[][..], &[][..], Vec::new());
    let mut rest = &bytes[8..];
    loop {
        let cut = "file is cut off";
        let len = be_u32(rest.get(..8).ok_or(cut)?) as usize;
        let body = rest[8..].get(..len).ok_or(cut)?;
        let sum = rest.get(8 + len..12 + len).ok_or(cut)?;
        if crc32(&[rest[4], rest[5], rest[6], rest[7]], body) != be_u32(sum) {
            return Err("the checksum of a chunk is wrong, so the file is damaged".into());
        }
        match &rest[4..8] {
            b"IHDR" if head.is_none() && len == 13 => head = Some(body),
            b"PLTE" => palette = body,
            b"tRNS" => clear = body,
            b"IDAT" => data.extend_from_slice(body),
            b"IEND" => break,
            // Critical chunks have an upper-case first letter.
            kind if kind[0].is_ascii_uppercase() => return Err("unknown critical chunk".into()),
            _ => {}
        }
        rest = &rest[12 + len..];
    }
    let head = head.ok_or("no IHDR chunk")?;
    let (width, height, depth, kind) = (be_u32(head) as usize, be_u32(&head[4..]) as usize, head[8] as usize, head[9]);
    if !(1..=MAX_SIZE).contains(&width) || !(1..=MAX_SIZE).contains(&height) {
        return Err(format!("{width}x{height} pixels; 1 to {MAX_SIZE} are supported"));
    }
    if head[10..13] != [0, 0, 0] {
        return Err("interlaced pictures are not supported".into());
    }
    let channels = match (kind, depth) {
        (0 | 3, 1 | 2 | 4 | 8) => 1,
        (2, 8) => 3,
        (4, 8) => 2,
        (6, 8) => 4,
        _ => return Err(format!("{depth}-bit pixels of PNG colour type {kind} are not supported; save it with 8 bits")),
    };
    if !clear.is_empty() && kind != 3 {
        return Err("a transparent colour (tRNS) without a palette is not supported".into());
    }

    let row_len = (width * channels * depth).div_ceil(8);
    let raw_len = height * (row_len + 1);
    // The zlib frame is two bytes in front and a checksum of four behind.
    let (stream, sum) = match data.as_slice() {
        [cmf, flg, body @ ..] if cmf & 15 == 8 && flg & 32 == 0 && body.len() > 4 => body.split_at(body.len() - 4),
        _ => return Err("pixel data is damaged".into()),
    };
    let mut raw = inflate(stream, raw_len).map_err(|_| "pixel data is damaged")?;
    if raw.len() != raw_len || adler32(&raw) != be_u32(sum) {
        return Err("pixel data is damaged".into());
    }

    let mut rows = Vec::with_capacity(height * row_len);
    let mut prev = vec![0; row_len];
    for line in raw.chunks_exact_mut(row_len + 1) {
        let (filter, row) = line.split_first_mut().expect("a row has a filter byte");
        unfilter(*filter, row, &prev, (channels * depth).div_ceil(8))?;
        prev.copy_from_slice(row);
        rows.extend_from_slice(row);
    }
    Ok(Raw { width, height, channels, depth, kind, row_len, rows, palette: palette.to_vec(), clear: clear.to_vec() })
}

pub fn read(bytes: &[u8]) -> Result<Picture, String> {
    let raw = decode(bytes)?;
    let (width, height) = (raw.width, raw.height);
    let mut out = Picture { width, height, pixels: Vec::with_capacity(width * height), colours: Vec::new() };
    let mut known: BTreeMap<Colour, u32> = BTreeMap::new();
    for y in 0..height {
        for x in 0..width {
            let (rgb, alpha) = raw.pixel(x, y)?;
            let at = out.pixels.len();
            let colour = match alpha {
                255 => Some(rgb),
                0 => None,
                _ => return Err(format!("pixel [{}, {}] is half transparent", at % width, at / width)),
            };
            let id = *known.entry(colour).or_insert_with(|| {
                out.colours.push((colour, at));
                out.colours.len() as u32 - 1
            });
            out.pixels.push(id);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::unfilter;

    /// Of equal distances the left neighbour wins, then the one above.
    #[test]
    fn ties_of_filter_4_go_to_the_left() {
        let mut row = [250, 0];
        unfilter(4, &mut row, &[10, 13], 1).unwrap();
        assert_eq!(row, [4, 4]);
    }
}
