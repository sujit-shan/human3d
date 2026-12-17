/// Minimal, zero-dependency pure Rust JPEG APP1 EXIF parser.
/// Extracts `FocalLengthIn35mmFilm` (tag `0xA405` in ExifIFD `0x8769`) if present and > 5 mm.
pub fn parse_focal_35mm_from_jpeg(data: &[u8]) -> Option<f64> {
    if data.len() < 12 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }

    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        if data[pos] != 0xFF {
            break;
        }
        let marker = data[pos + 1];
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > data.len() {
            break;
        }
        if marker == 0xE1 {
            let payload = &data[pos + 4..pos + 2 + seg_len];
            if payload.len() > 14 && &payload[..6] == b"Exif\0\0" {
                if let Some(fl) = parse_tiff_focal_35mm(&payload[6..]) {
                    return Some(fl);
                }
            }
        }
        pos += 2 + seg_len;
    }
    None
}

fn read_u16(tiff: &[u8], off: usize, le: bool) -> Option<u16> {
    let b = tiff.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([b[0], b[1]])
    } else {
        u16::from_be_bytes([b[0], b[1]])
    })
}

fn read_u32(tiff: &[u8], off: usize, le: bool) -> Option<u32> {
    let b = tiff.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    })
}

fn find_tag(tiff: &[u8], ifd_off: usize, target_tag: u16, le: bool) -> Option<(u16, u32, usize)> {
    let count = read_u16(tiff, ifd_off, le)? as usize;
    for i in 0..count {
        let entry = ifd_off + 2 + i * 12;
        if entry + 12 > tiff.len() {
            break;
        }
        let tag = read_u16(tiff, entry, le)?;
        if tag == target_tag {
            let typ = read_u16(tiff, entry + 2, le)?;
            let val_or_off = read_u32(tiff, entry + 8, le)?;
            return Some((typ, val_or_off, entry + 8));
        }
    }
    None
}

fn parse_tiff_focal_35mm(tiff: &[u8]) -> Option<f64> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if read_u16(tiff, 2, le)? != 42 {
        return None;
    }
    let ifd0 = read_u32(tiff, 4, le)? as usize;
    let (_, exif_ifd_off, _) = find_tag(tiff, ifd0, 0x8769, le)?;
    let (typ, val_or_off, raw_off) = find_tag(tiff, exif_ifd_off as usize, 0xA405, le)?;
    // Type 3 = SHORT (2 bytes), embedded directly inside value/offset field
    let fl = if typ == 3 {
        read_u16(tiff, raw_off, le)? as f64
    } else {
        val_or_off as f64
    };
    (fl > 5.0).then_some(fl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_little_endian_exif_focal_35mm() {
        // Minimal JPEG SOI + APP1 Exif header with ExifIFD pointer (0x8769) and FocalLengthIn35mmFilm=26
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        // IFD0: 1 entry (0x8769 -> offset 26)
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x8769u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&26u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        // ExifIFD at 26: 1 entry (0xA405 = SHORT 26)
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0xA405u16.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&26u16.to_le_bytes());
        tiff.extend_from_slice(&0u16.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());

        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        let seg_len = (2 + 6 + tiff.len()) as u16;
        jpg.extend_from_slice(&seg_len.to_be_bytes());
        jpg.extend_from_slice(b"Exif\0\0");
        jpg.extend_from_slice(&tiff);
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        assert_eq!(parse_focal_35mm_from_jpeg(&jpg), Some(26.0));
    }
}
