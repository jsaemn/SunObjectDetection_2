"""Build a co-registered AIA 193/211 and SWPC segmentation dataset from CHASM archives."""
from __future__ import annotations

import argparse
import io
import json
import pickle
import re
import tarfile
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import FITSFixedWarning, WCS
from PIL import Image
from scipy import ndimage as ndi


WAVES = (193, 211)
ARCHIVE_URLS = {
    'tool_selections.tar.gz': '17XR3TII5onfWo67E3uyBjpYXPYzB-Tna',
    'drawings.tar.gz': '1fN39pkp0SjalGKEWq7pe_LMLxA0K1bKN',
    'aia.tar.gz': '187B-SLk7pZLtoj1XUmPRRsQoePdsy3qK',
}


class SelectionUnpickler(pickle.Unpickler):
    """The published info.npy contains object arrays of dictionaries and NumPy masks."""
    allowed = {
        ('numpy', 'ndarray'): np.ndarray,
        ('numpy', 'dtype'): np.dtype,
        ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
        ('numpy._core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
        ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
        ('numpy._core.multiarray', 'scalar'): np.core.multiarray.scalar,
    }

    def find_class(self, module, name):
        try:
            return self.allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f'Unsupported object in selection: {module}.{name}') from None


def selection(payload):
    with np.load(io.BytesIO(payload)) as metadata:
        if str(metadata['Quality']) != 'Good' or not bool(metadata['All Detected']):
            return None
        expected = int(metadata['True CHs'])
        if expected == 0:
            return False
    with zipfile.ZipFile(io.BytesIO(payload)) as archive, archive.open('info.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError(f'Unexpected info.npy format: {version}')
        _, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if not dtype.hasobject:
            raise ValueError('Expected object metadata')
        regions = SelectionUnpickler(stream).load()
    if len(regions) != expected or any(region['flagged'] for region in regions):
        return None
    masks = [np.asarray(region['mask_region']['segmentation'], dtype=bool) for region in regions]
    if not masks:
        return False
    merged = masks[0].copy()
    for mask in masks[1:]:
        merged |= mask
    return merged


def tar_members(path, accept):
    # Reads a complete archive or a gzip prefix containing the required members.
    with tarfile.open(path, 'r|gz') as archive:
        try:
            for member in archive:
                if member.isfile() and accept(member.name):
                    yield member.name, archive.extractfile(member).read()
        except (tarfile.ReadError, EOFError):
            return


def fit_disk(image):
    """Fit the black disk circle in a north-up SWPC drawing and score limb support."""
    w, h = image.size
    gray = np.asarray(image.convert('L').resize((round(512 * w / h), 512), Image.Resampling.LANCZOS))
    blur = cv2.GaussianBlur(gray, (7, 7), 1.4)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=45,
                               param1=110, param2=34, minRadius=195, maxRadius=245)
    if circles is None:
        raise ValueError('SWPC disk circle missing')
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    dx, dy = np.cos(theta), np.sin(theta)
    candidates = []
    for cx, cy, radius in circles[0]:
        if not (0.38 < cx / gray.shape[1] < 0.60 and 0.40 < cy / 512 < 0.59):
            continue
        delta = np.arange(-8, 9)[:, None]
        sample = ndi.map_coordinates(gray.astype(np.float32),
            [cy + (radius + delta) * dy, cx + (radius + delta) * dx], order=1, cval=255)
        idx = sample.argmin(axis=0)
        dark = sample[idx, np.arange(len(theta))] < 150
        if dark.mean() < 0.58:
            continue
        x = cx + (radius + delta[idx, 0]) * dx
        y = cy + (radius + delta[idx, 0]) * dy
        inlier = dark
        for _ in range(3):
            xy = np.column_stack((2 * x[inlier], 2 * y[inlier], np.ones(inlier.sum())))
            fx, fy, c = np.linalg.lstsq(xy, x[inlier] ** 2 + y[inlier] ** 2, rcond=None)[0]
            fr = np.sqrt(c + fx ** 2 + fy ** 2)
            inlier = dark & (np.abs(np.hypot(x - fx, y - fy) - fr) < 3.2)
            if inlier.sum() < 150:
                break
        candidates.append((float(inlier.mean()), fx, fy, fr))
    if not candidates or max(candidates)[0] < 0.53:
        raise ValueError('Weak SWPC limb fit')
    support, center_x, center_y, radius = max(candidates)
    return ((center_x + .5) * w / gray.shape[1] - .5,
            (center_y + .5) * h / 512 - .5, radius * h / 512, support)


def drawing_masks(archives, years, size):
    records = {}
    for name, payload in tar_members(archives / 'tool_selections.tar.gz', lambda n: n.endswith('.npz')):
        match = re.search(r'(\d{8})_(\d{4})\.npz$', name)
        if not match or int(match[1][:4]) not in years:
            continue
        moment = datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M')
        records[moment.strftime('%Y%m%d_%H%M')] = (moment, payload)
    grid = (np.arange(size) + .5 - size / 2) / (size * .45)
    y, x = np.meshgrid(grid, grid, indexing='ij')
    disk = np.hypot(x, y) <= .93
    masks, rejected = {}, []
    for name, payload in tar_members(archives / 'drawings.tar.gz',
                                      lambda n: n.endswith('.jpg') and Path(n).stem[-13:] in records):
        moment, labels = records[Path(name).stem[-13:]]
        date = moment.date().isoformat()
        reference = selection(labels)
        if reference is None:
            continue
        try:
            with Image.open(io.BytesIO(payload)) as image:
                cx, cy, radius, support = fit_disk(image)
                if reference is not False and reference.shape != (image.height, image.width):
                    raise ValueError('Drawing and mask dimensions differ')
            mask = np.zeros_like(disk) if reference is False else ndi.map_coordinates(
                reference, [cy - radius * y, cx + radius * x], order=0, prefilter=False)
            if reference is not False and (mask & disk).sum() > .35 * disk.sum():
                raise ValueError('Reference covers over 35% of the working disk')
            masks[date] = (moment, mask & disk, support, name)
        except ValueError as exc:
            rejected.append({'date': date, 'reason': str(exc)})
    return masks, x, y, disk, rejected


def read_aia(payload):
    # These CHASM tile-compressed FITS trigger an Astropy length warning for
    # the virtual image HDU. Check the physical compressed table and heap.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'File may have been truncated:', AstropyUserWarning)
        with fits.open(io.BytesIO(payload), disable_image_compression=True) as physical:
            i = next(i for i, hdu in enumerate(physical)
                     if hdu.header.get('ZIMAGE') or hdu.is_image and hdu.header.get('NAXIS') == 2)
            raw = physical[i]
            info, header = raw.fileinfo(), raw.header
            data_len = (header['NAXIS1'] * header['NAXIS2'] + header['PCOUNT']
                        if header.get('ZIMAGE') else info['datSpan'])
            if info['datLoc'] + data_len > len(payload):
                raise ValueError('Truncated AIA payload')
        with fits.open(io.BytesIO(payload), memmap=False) as hdus:
            return np.asarray(hdus[i].data, dtype=np.float32), hdus[i].header.copy()


def reproject(payload, x, y):
    data, h = read_aia(payload)
    if h.get('QUALITY') != 0 or not 0 < float(h.get('EXPTIME', 0)) < 30:
        raise ValueError('AIA QUALITY or exposure')
    if data.shape[0] < x.shape[0]:
        raise ValueError('Input finer grid required')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        wcs = WCS(h).celestial
    rsun = float(h['RSUN_OBS'])
    lon = x * rsun * u.arcsec.to(wcs.wcs.cunit[0])
    lat = y * rsun * u.arcsec.to(wcs.wcs.cunit[1])
    px, py = wcs.all_world2pix(lon, lat, 0)
    # Suppress aliasing when reducing the 512px source to the common grid.
    sigma = 0.40 * rsun / abs(float(h['CDELT1'])) / (.45 * x.shape[0])
    valid = np.isfinite(data)
    smoothed = (ndi.gaussian_filter(np.where(valid, data, 0), sigma) /
                np.maximum(ndi.gaussian_filter(valid.astype(np.float32), sigma), 1e-6))
    plane = ndi.map_coordinates(smoothed, [py, px], order=1, cval=np.nan, prefilter=False)
    moment = datetime.fromisoformat(str(h['T_OBS']).rstrip('Z'))
    return plane, moment


def build(archives, aia, years, size, maximum_gap, out):
    masks, x, y, disk, rejected = drawing_masks(archives, years, size)
    frames = {}
    pattern = re.compile(r'/(193|211)/(\d{4}-\d{2}-\d{2})\.fits$')
    wanted = {f'{wave}/{day}.fits' for day in masks for wave in WAVES}
    for name, payload in tar_members(aia, lambda n: '/'.join(n.split('/')[-2:]) in wanted):
        match = pattern.search(name)
        wave, day = int(match[1]), match[2]
        wanted.discard(f'{wave}/{day}.fits')
        try:
            image, moment = reproject(payload, x, y)
            if abs((moment - masks[day][0]).total_seconds()) > maximum_gap:
                raise ValueError('AIA and drawing exceed the time tolerance')
            if not np.isfinite(image[disk]).all() or np.median(image[disk]) <= 0:
                raise ValueError('AIA working disk nonfinite or has a nonpositive median')
            frames.setdefault(day, {})[wave] = (image, moment, name)
        except (ValueError, OSError, StopIteration) as exc:
            rejected.append({'date': day, 'wave': wave, 'reason': str(exc)})
        if not wanted:
            break
    dates, images, targets, metadata = [], [], [], []
    for day, (drawing_time, mask, support, drawing_name) in sorted(masks.items()):
        pair = frames.get(day, {})
        if not all(w in pair for w in WAVES):
            rejected.append({'date': day, 'reason': 'AIA 193/211 pair unavailable'})
            continue
        if abs((pair[193][1] - pair[211][1]).total_seconds()) > 60:
            rejected.append({'date': day, 'reason': 'AIA channels over 60 s apart'})
            continue
        dates.append(day)
        images.append(np.stack([np.where(disk, pair[w][0], 0) for w in WAVES]))
        targets.append(mask)
        metadata.append({'date': day, 'drawing': drawing_name, 'drawing_time_utc': drawing_time.isoformat(),
                         'limb_support': round(support, 3), 'fits': [pair[w][2] for w in WAVES],
                         'observation_utc': [pair[w][1].isoformat() for w in WAVES]})
    if not dates:
        raise ValueError('No matching annotated observations')
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dates=np.array(dates), images=np.asarray(images, dtype=np.float32),
                        target=np.stack(targets), disk=disk, rho=np.hypot(x, y).astype(np.float32))
    out.with_suffix('.json').write_text(json.dumps({'included': metadata, 'excluded': rejected}, indent=2))
    print(f'{len(dates)} dates, {len(rejected)} exclusions, {dates[0]} .. {dates[-1]}', flush=True)


def main():
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--aia', type=Path)
    parser.add_argument('--years', type=int, nargs='+', default=[2024])
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--maximum-gap', type=int, default=900, help='Maximum AIA to drawing gap in seconds')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 64 <= args.size <= 512 or args.size % 8 or args.out.suffix != '.npz':
        parser.error('Use a .npz output and a size from 64 to 512 divisible by 8')
    build(args.archives, args.aia or args.archives / 'aia.tar.gz', set(args.years),
          args.size, args.maximum_gap, args.out)


if __name__ == '__main__':
    main()
