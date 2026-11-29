//! Base-mode page preprocessing, as upstream `infer`: EXIF-orient, fit the
//! page into the square with `PIL.ImageOps.pad` (bicubic, centred, padded with
//! the mean colour) and normalize with mean = std = 0.5.

use image::{imageops, DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage};
use local_error::{InfraError, Result};
use std::path::Path;

/// Pad colour: `int(0.5 * 255)` per channel.
const PAD: u8 = 127;

pub fn load_page(path: &Path) -> Result<RgbImage> {
    let reader = ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .map_err(|e| InfraError::io(Some(path.to_path_buf()), e))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| InfraError::BadRequest(format!("decode image {}: {e}", path.display())))?;
    let orientation = decoder.orientation().ok();
    let mut image = DynamicImage::from_decoder(decoder)
        .map_err(|e| InfraError::BadRequest(format!("decode image {}: {e}", path.display())))?;
    if let Some(orientation) = orientation {
        image.apply_orientation(orientation);
    }
    let image = image.to_rgb8();
    if image.width() == 0 || image.height() == 0 {
        return Err(InfraError::BadRequest(format!(
            "image {} has no pixels",
            path.display()
        )));
    }
    Ok(image)
}

/// A page's pixel size as `load_page` gives it (EXIF rotation applied), from
/// the file header alone.
pub fn page_size(path: &Path) -> Result<(u32, u32)> {
    let reader = ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .map_err(|e| InfraError::io(Some(path.to_path_buf()), e))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| InfraError::BadRequest(format!("decode image {}: {e}", path.display())))?;
    let (width, height) = decoder.dimensions();
    let rotated = matches!(
        decoder.orientation().ok(),
        Some(
            image::metadata::Orientation::Rotate90
                | image::metadata::Orientation::Rotate270
                | image::metadata::Orientation::Rotate90FlipH
                | image::metadata::Orientation::Rotate270FlipH
        )
    );
    if width == 0 || height == 0 {
        return Err(InfraError::BadRequest(format!(
            "image {} has no pixels",
            path.display()
        )));
    }
    Ok(if rotated {
        (height, width)
    } else {
        (width, height)
    })
}

/// `[3, size, size]` CHW floats in [-1, 1].
pub fn page_tensor(image: &RgbImage, size: u32) -> Vec<f32> {
    let (width, height) = pad_size(image.width(), image.height(), size);
    let resized = imageops::resize(image, width, height, imageops::FilterType::CatmullRom);
    let mut canvas = RgbImage::from_pixel(size, size, Rgb([PAD; 3]));
    let x = round_half_even(f64::from(size - width) * 0.5);
    let y = round_half_even(f64::from(size - height) * 0.5);
    imageops::replace(&mut canvas, &resized, x, y);

    let plane = (size * size) as usize;
    let mut tensor = vec![0.0f32; 3 * plane];
    for (i, pixel) in canvas.pixels().enumerate() {
        for c in 0..3 {
            tensor[c * plane + i] = f32::from(pixel[c]) / 127.5 - 1.0;
        }
    }
    tensor
}

/// Upstream `dynamic_preprocess`: the (columns, rows) of tiles for a page, or
/// `None` when it fits one tile (gundam then reads only the global view).
/// The grid's aspect ratio is the closest to the page's among those of
/// `min_tiles..=max_tiles` tiles; a tie goes to the larger grid when the page
/// has more than half its pixels.
pub fn tile_grid(
    width: u32,
    height: u32,
    tile: u32,
    min_tiles: usize,
    max_tiles: usize,
) -> Option<(usize, usize)> {
    if width <= tile && height <= tile {
        return None;
    }
    let mut ratios = Vec::new();
    for n in min_tiles..=max_tiles {
        for i in 1..=n {
            for j in 1..=n {
                let count = i * j;
                if (min_tiles..=max_tiles).contains(&count) && !ratios.contains(&(i, j)) {
                    ratios.push((i, j));
                }
            }
        }
    }
    // Python sorts the set by area (stable over the set's iteration order,
    // which for equal areas only matters on exact ties below).
    ratios.sort_by_key(|&(i, j)| i * j);
    let aspect = f64::from(width) / f64::from(height);
    let area = f64::from(width) * f64::from(height);
    let mut best = (1, 1);
    let mut best_diff = f64::INFINITY;
    for (i, j) in ratios {
        let diff = (aspect - i as f64 / j as f64).abs();
        if diff < best_diff {
            best = (i, j);
            best_diff = diff;
        } else if diff == best_diff
            && area > 0.5 * f64::from(tile) * f64::from(tile) * (i * j) as f64
        {
            best = (i, j);
        }
    }
    Some(best)
}

/// The `(w, h)` grid's tiles as `[w*h, 3, tile, tile]` CHW floats in [-1, 1],
/// row by row: the page resized to `tile*w x tile*h` (no padding) and cut up.
pub fn tile_tensors(image: &RgbImage, grid: (usize, usize), tile: u32) -> Vec<f32> {
    let (w, h) = grid;
    let resized = imageops::resize(
        image,
        tile * w as u32,
        tile * h as u32,
        imageops::FilterType::CatmullRom,
    );
    let plane = (tile * tile) as usize;
    let mut tensor = vec![0.0f32; w * h * 3 * plane];
    for t in 0..w * h {
        let (x0, y0) = ((t % w) as u32 * tile, (t / w) as u32 * tile);
        let base = t * 3 * plane;
        for y in 0..tile {
            for x in 0..tile {
                let pixel = resized.get_pixel(x0 + x, y0 + y);
                let i = (y * tile + x) as usize;
                for c in 0..3 {
                    tensor[base + c * plane + i] = f32::from(pixel[c]) / 127.5 - 1.0;
                }
            }
        }
    }
    tensor
}

/// The size `ImageOps.pad` resizes to: the long side fills the square.
fn pad_size(width: u32, height: u32, size: u32) -> (u32, u32) {
    let ratio = f64::from(width) / f64::from(height);
    if ratio > 1.0 {
        (
            size,
            (round_half_even(f64::from(size) / ratio) as u32).max(1),
        )
    } else {
        (
            (round_half_even(f64::from(size) * ratio) as u32).max(1),
            size,
        )
    }
}

/// Python's `round`.
fn round_half_even(value: f64) -> i64 {
    let floor = value.floor();
    let diff = value - floor;
    let rounded = if diff > 0.5 || (diff == 0.5 && floor % 2.0 != 0.0) {
        floor + 1.0
    } else {
        floor
    };
    rounded as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_size_fills_the_long_side() {
        assert_eq!(pad_size(2000, 1000, 1024), (1024, 512));
        assert_eq!(pad_size(1000, 2000, 1024), (512, 1024));
        assert_eq!(pad_size(300, 300, 1024), (1024, 1024));
        // Small pages are scaled up, not stretched.
        assert_eq!(pad_size(400, 100, 1024), (1024, 256));
    }

    #[test]
    fn tile_grid_matches_upstream() {
        // Values from upstream dynamic_preprocess (min 2, max 16, 640).
        // (the export script's tile_grid, a copy of upstream's code)
        assert_eq!(tile_grid(600, 400, 640, 2, 16), None);
        assert_eq!(tile_grid(1241, 1754, 640, 2, 16), Some((2, 3)));
        assert_eq!(tile_grid(2000, 1000, 640, 2, 16), Some((4, 2)));
        assert_eq!(tile_grid(1888, 1180, 640, 2, 16), Some((5, 3)));
        assert_eq!(tile_grid(1000, 4000, 640, 2, 16), Some((2, 8)));
        assert_eq!(tile_grid(1182, 2000, 640, 2, 16), Some((3, 5)));
    }

    #[test]
    fn round_matches_python() {
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(2.6), 3);
    }

    #[test]
    fn page_tensor_pads_with_the_mean_colour() {
        let image = RgbImage::from_pixel(100, 50, Rgb([255, 255, 255]));
        let tensor = page_tensor(&image, 64);
        let plane = 64 * 64;
        assert_eq!(tensor.len(), 3 * plane);
        // Top-left corner is padding, the centre is the white page.
        assert!((tensor[0] - (127.0 / 127.5 - 1.0)).abs() < 1e-6);
        assert!((tensor[32 * 64 + 32] - 1.0).abs() < 1e-6);
    }
}
