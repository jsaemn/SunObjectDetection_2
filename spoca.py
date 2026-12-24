#!/usr/bin/env python3
"""Прозрачная учебная реализация FCM и пространственных SPoCA/SPoCA2-style.

Зависимости: numpy, scipy; для FITS — astropy, для рисунка — matplotlib.
Установка: python -m pip install numpy scipy astropy matplotlib

Пример с массивом, уже откалиброванным и исправленным за limb brightening:
    from spoca import segment
    result = segment(image, disk_mask, method="spoca2", min_area=100)
    ch_mask = result["ch_mask"]
    membership = result["membership"]  # (C, H, W), не вероятности для PCM

Командная строка (FITS: стандартная геометрия full-disk AIA):
    python spoca.py image.fits --method spoca2 --bin 4 --min-area 100
    python spoca.py image.fits --method fcm --bin 4
    python spoca.py --demo --output demo.npz --plot demo.png

Методы:
  fcm: Fuzzy C-means, сумма принадлежностей классов = 1.
  spoca: пространственный PCM, инициализированный FCM; eta фиксированы.
  spoca2 (по умолчанию): более компактные принадлежности, показатель 2/(m-1)
         вместо 1/(m-1), чтобы уменьшить риск совпадения кластеров.
         eta_scale регулирует ширину классов PCM; на приведённых AIA кадрах
         значение 0.01 помогает сохранить раздельные центры (эмпирический выбор).
         При таком масштабе абсолютные принадлежности могут быть малы;
         интерпретируйте метки как относительное сравнение классов.
         В отличие от полного SPoCA-suite, адаптивные ограничения eta,
         временной трекинг и сглаживание центров по серии здесь не реализованы.
         При совпадении центров выдаётся предупреждение.

Нормировка: каждый канал делится на медиану внутри маски, затем берётся sqrt.
Отрицательные интенсивности обрезаются до нуля; NaN/Inf исключаются.
Это не замена калибровке AIA, коррекции деградации, совмещению каналов или
коррекции limb brightening: выполните их до segment для научного применения.
FCM здесь работает по всем пикселям, а не по гистограмме, как HFCM каталога.
min_area — площадь в ПИКСЕЛЯХ текущего массива, не в arcsec².
Самый тёмный кластер — лишь кандидат CH: различение филаментов требует
дополнительной информации. Метод всегда выделяет заданное число кластеров,
даже когда физических корональных дыр на снимке нет.

Математическое ядро (j — пиксель, i — кластер):
  A_jk = нормированные веса валидных соседей k пикселя j;
  D_ij = sum_k A_jk ||x_k - b_i||²;
  J = sum_ij u_ij**m * D_ij + sum_ij eta_i * (1-u_ij)**m;
  u_ij = 1 / (1 + (D_ij / eta_i)**(1/(m-1)));
  b_i = sum_j u_ij**m * (sum_k A_jk*x_k) / sum_j u_ij**m.
Последняя формула учитывает пространственное расстояние: пересчитывать
центр только по исходным x_j при таком J было бы несогласованно.
Для spoca2 показатель в u удваивается, как в Verbeeck et al.; приведённая
выше функция J служит только диагностикой и может не убывать.

Источники: Barra et al. (2009), doi:10.1051/0004-6361/200811416;
Verbeeck et al. (2014), doi:10.1051/0004-6361/201321243;
https://spoca.oma.be/ . Это независимая реализация ядра, не официальный код.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit


def _distance(x, q, centers):
    """D = E[||x||²] - 2 E[x]·b + ||b||²; shape (N, C)."""
    return np.maximum(
        q[:, None] - 2 * (x @ centers.T)
        + np.sum(centers * centers, axis=1)[None, :], 0.0
    )


def _fcm_membership(d, m):
    # Softmax в log-пространстве; отдельно обрабатываем точное попадание в центр.
    zero = d <= 1e-14
    logits = -np.log(np.maximum(d, 1e-14)) / (m - 1)
    logits -= logits.max(axis=1, keepdims=True)
    u = np.exp(logits)
    u /= u.sum(axis=1, keepdims=True)
    exact = zero.any(axis=1)
    u[exact] = zero[exact] / zero[exact].sum(axis=1, keepdims=True)
    return u


def _initial_centers(x, n_clusters):
    order = np.argsort(x.mean(axis=1))
    indices = np.rint(np.linspace(.02, .98, n_clusters) * (len(x) - 1)).astype(int)
    centers = x[order[indices]].copy()
    if len(np.unique(centers, axis=0)) == n_clusters:
        return centers
    # Для дискретных изображений квантили могут совпасть.
    centers = [x[order[len(x) // 2]].copy()]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, n_clusters):
        nearest = np.minimum(nearest, np.sum((x - centers[-1]) ** 2, axis=1))
        k = int(np.argmax(nearest))
        if nearest[k] <= 1e-14:
            raise ValueError("Слишком мало различных интенсивностей для n_clusters.")
        centers.append(x[k].copy())
    return np.asarray(centers)


def _fcm(x, n_clusters, m, max_iter, tol):
    centers = _initial_centers(x, n_clusters)
    q = np.sum(x * x, axis=1)
    history = []
    converged = False
    for iteration in range(1, max_iter + 1):
        d = _distance(x, q, centers)
        u = _fcm_membership(d, m)
        w = u ** m
        new = (w.T @ x) / np.maximum(w.sum(axis=0)[:, None], 1e-14)
        shift = np.linalg.norm(new - centers) / max(np.linalg.norm(centers), 1e-14)
        centers = new
        d = _distance(x, q, centers)
        u = _fcm_membership(d, m)
        history.append(float(np.sum(u ** m * d)))
        if shift < tol:
            converged = True
            break
    return centers, u, history, iteration, converged


def _local_moments(features, valid, radius, alpha):
    """Центральный вес 1; суммарный вес соседей alpha; нормировка на маске."""
    size = 2 * radius + 1
    kernel = np.full((size, size), alpha / (size * size - 1), dtype=float)
    kernel[radius, radius] = 1.0
    denominator = ndi.convolve(valid.astype(float), kernel, mode="constant", cval=0)
    denominator = np.maximum(denominator, 1e-14)
    local = np.empty_like(features)
    for channel in range(features.shape[-1]):
        local[..., channel] = ndi.convolve(
            features[..., channel], kernel, mode="constant", cval=0
        ) / denominator
    q = ndi.convolve(np.sum(features ** 2, axis=-1), kernel,
                     mode="constant", cval=0) / denominator
    return local[valid], q[valid]


def segment(image, mask=None, *, method="spoca2", n_clusters=3, m=2.0,
            radius=1, alpha=1.0, max_iter=100, tol=1e-5,
            min_area=0, opening_radius=0, closing_radius=0, eta_scale=1.0):
    """Сегментация (H,W) или совмещённых каналов (H,W,P).

    mask: bool (H,W), True только на нужной части солнечного диска.
    radius: радиус квадратной окрестности, в пикселях; alpha: её вес.
    n_clusters=3: CH, QS, AR. При C=4 — CH, два подкласса QS, AR.
    label map: -1 вне маски, 0 CH, 1..C-2 QS, C-1 AR (кандидаты).
    semantic_map: -1 вне маски, 0 CH, 1 QS, 2 AR.
    ch_mask: очищенная бинарная маска CH; labels/semantic_map остаются сырыми.
    centers и eta находятся в нормированном sqrt-пространстве признаков.
    history: значение целевой функции после каждой полной итерации;
             для spoca2 — диагностическое значение исходной PCM-функции.
    eta_scale: множитель начальной ширины PCM-кластеров; значения < 1
               могут уменьшить совпадение центров, но требуют проверки.
    """
    raw = np.asarray(image, dtype=float)
    if raw.ndim == 2:
        raw = raw[..., None]
    if raw.ndim != 3 or raw.shape[-1] == 0:
        raise ValueError("image должен иметь форму (H,W) или (H,W,P).")
    if method not in {"fcm", "spoca", "spoca2"}:
        raise ValueError("method: 'fcm', 'spoca' или 'spoca2'.")
    if not np.isfinite(m) or m <= 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Нужны конечные m > 1 и tol > 0.")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha должен быть конечным и >= 0.")
    if not np.isfinite(eta_scale) or eta_scale <= 0:
        raise ValueError("eta_scale должен быть конечным и > 0.")
    for name, value, lower in [("n_clusters", n_clusters, 3), ("radius", radius, 1),
                               ("max_iter", max_iter, 1), ("min_area", min_area, 0),
                               ("opening_radius", opening_radius, 0),
                               ("closing_radius", closing_radius, 0)]:
        if not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f"{name} должен быть целым >= {lower}.")
    valid = np.all(np.isfinite(raw), axis=-1)
    if mask is not None:
        supplied = np.asarray(mask, dtype=bool)
        if supplied.shape != valid.shape:
            raise ValueError("mask должна иметь форму (H,W).")
        valid &= supplied
    if valid.sum() < n_clusters:
        raise ValueError("Слишком мало валидных пикселей внутри mask.")
    positive = np.maximum(raw[valid], 0)
    scale = np.median(positive, axis=0)
    if np.any(scale <= 0):
        raise ValueError("Медиана каждого канала внутри маски должна быть > 0.")
    features = np.zeros_like(raw)
    features[valid] = np.sqrt(positive / scale)
    x = features[valid]
    centers, u, fcm_history, fcm_iter, fcm_converged = _fcm(
        x, n_clusters, m, max_iter, tol
    )
    eta = None
    history, iterations, converged = fcm_history, fcm_iter, fcm_converged
    if method in {"spoca", "spoca2"}:
        local_x, local_q = _local_moments(features, valid, radius, alpha)
        d = _distance(local_x, local_q, centers)
        w = u ** m
        eta = np.maximum(eta_scale * np.sum(w * d, axis=0) / w.sum(axis=0), 1e-12)
        # Фиксированное eta исключает его самопроизвольное схлопывание.
        def memberships(dist):
            exponent = (2.0 if method == "spoca2" else 1.0) / (m - 1)
            return expit(-(np.log(np.maximum(dist, 1e-30)) - np.log(eta)) * exponent)
        u = memberships(d)
        history = []
        converged = False
        for iterations in range(1, max_iter + 1):
            w = u ** m
            new = (w.T @ local_x) / np.maximum(w.sum(axis=0)[:, None], 1e-14)
            shift = np.linalg.norm(new - centers) / max(np.linalg.norm(centers), 1e-14)
            centers = new
            d = _distance(local_x, local_q, centers)
            u = memberships(d)
            history.append(float(np.sum(u ** m * d + eta * (1 - u) ** m)))
            if shift < tol:
                converged = True
                break
        separation = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
        np.fill_diagonal(separation, np.inf)
        if separation.min() < 1e-3 * max(np.linalg.norm(centers), 1e-14):
            warnings.warn("Центры PCM сблизились: проверьте карту или используйте method='fcm'.",
                          RuntimeWarning)
    if not converged:
        warnings.warn("Достигнут max_iter: центры ещё не сошлись.", RuntimeWarning)
    # В многоканальном случае это эвристика упорядочения по средней яркости.
    order = np.argsort(centers.mean(axis=1))
    centers, u = centers[order], u[:, order]
    if eta is not None:
        eta = eta[order]
    labels = np.full(valid.shape, -1, dtype=np.int16)
    labels[valid] = np.argmax(u, axis=1)
    membership = np.zeros((n_clusters,) + valid.shape, dtype=np.float32)
    membership[:, valid] = u.T
    ch_mask = (labels == 0)
    for operation, r in [(ndi.binary_opening, opening_radius),
                         (ndi.binary_closing, closing_radius)]:
        if r:
            yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
            ch_mask = operation(ch_mask, structure=(xx * xx + yy * yy <= r * r)) & valid
    regions, _ = ndi.label(ch_mask, structure=np.ones((3, 3)))
    sizes = np.bincount(regions.ravel())
    keep = sizes >= min_area
    keep[0] = False
    ch_mask = keep[regions] & valid
    semantic = np.full(valid.shape, -1, dtype=np.int8)
    semantic[valid] = 1
    semantic[labels == 0] = 0
    semantic[labels == n_clusters - 1] = 2
    return dict(labels=labels, semantic_map=semantic, ch_mask=ch_mask,
                membership=membership, valid_mask=valid, centers=centers,
                eta=eta, scale=scale, history=np.asarray(history),
                fcm_history=np.asarray(fcm_history), iterations=iterations,
                converged=converged, method=method)


def remove_small(mask, minimum=35):
    """Keep eight-connected components with at least minimum pixels."""
    labels, _ = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum
    keep[0] = False
    return keep[labels]


def candidate_mask(dark, i193, i211, mask, a=0.45, b=0.65, *, minimum=35):
    """Apply the two-band brightness cuts and morphology used in the EDA."""
    selected = dark & mask & (i193 < a * np.median(i193[mask])) & (i211 < b * np.median(i211[mask]))
    opened = ndi.binary_opening(selected, structure=ndi.generate_binary_structure(2, 1))
    return remove_small(opened & mask, minimum)


def read_aia_fits(path, binning=1):
    """Читает стандартный full-disk AIA FITS, не выполняя aia_prep.

    Использует первый двумерный HDU, CRPIX/CRVAL/CDELT, RSUN_OBS, PC или CROTA2.
    Маска приближённо вычислена в угловой плоскости HPLN/HPLT; для нестандартной
    WCS/репроекции создайте маску через SunPy и вызовите segment напрямую.
    Возвращает DN/s (если BUNIT не содержит /s), маску и площадь пикселя arcsec².
    """
    if not isinstance(binning, int) or binning < 1:
        raise ValueError("binning должен быть целым >= 1.")
    from astropy.io import fits
    from astropy import units as units
    with fits.open(path, memmap=False) as hdus:
        hdu = next((h for h in hdus if h.data is not None and h.data.ndim == 2), None)
        if hdu is None:
            raise ValueError("В FITS нет двумерного изображения.")
        image, header = np.asarray(hdu.data, dtype=float).copy(), hdu.header.copy()
    if not (str(header.get("CTYPE1", "")).startswith("HPLN") and
            str(header.get("CTYPE2", "")).startswith("HPLT")):
        raise ValueError("Ожидается AIA HPLN/HPLT WCS; передайте массив и mask напрямую.")
    unit_factors = np.array([
        units.Unit(header.get(f"CUNIT{k}", "arcsec")).to(units.arcsec)
        for k in (1, 2)
    ])
    delta = np.array([header["CDELT1"], header["CDELT2"]]) * unit_factors
    if "PC1_1" in header or "PC2_2" in header:
        pc = np.array([[header.get("PC1_1", 1.), header.get("PC1_2", 0.)],
                       [header.get("PC2_1", 0.), header.get("PC2_2", 1.)]])
    else:
        angle = np.deg2rad(header.get("CROTA2", 0.))
        # Legacy CROTA WCS: CD = rotation @ diag(CDELT).
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        pc = np.diag(1 / delta) @ rotation @ np.diag(delta)
    cd = np.diag(delta) @ pc
    if abs(np.linalg.det(cd)) < 1e-14:
        raise ValueError("Вырожденная WCS.")
    if "CD1_1" in header:
        raise ValueError("CD-matrix WCS: создайте геометрию через SunPy.")
    rsun = float(header["RSUN_OBS"])
    if not np.isfinite(rsun) or rsun <= 0:
        raise ValueError("Некорректный RSUN_OBS.")
    yy, xx = np.indices(image.shape, dtype=float)
    dx, dy = xx + 1 - header["CRPIX1"], yy + 1 - header["CRPIX2"]
    tx = cd[0, 0] * dx + cd[0, 1] * dy + header.get("CRVAL1", 0.) * unit_factors[0]
    ty = cd[1, 0] * dx + cd[1, 1] * dy + header.get("CRVAL2", 0.) * unit_factors[1]
    mask = tx * tx + ty * ty <= rsun * rsun
    bunit = str(header.get("BUNIT", "")).lower().replace(" ", "")
    is_rate = any(token in bunit for token in ("/s", "s-1", "s^-1", "s**-1"))
    if not is_rate:
        exposure = float(header["EXPTIME"])
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("Некорректный EXPTIME.")
        image /= exposure
    if binning > 1:
        # Среднее конечных пикселей внутри диска; блоки за лимбом исключаются.
        h, w = (n // binning for n in image.shape)
        shape = (h, binning, w, binning)
        crop = image[:h * binning, :w * binning]
        good = mask[:h * binning, :w * binning] & np.isfinite(crop)
        count = good.reshape(shape).sum(axis=(1, 3))
        total = np.where(good, crop, 0).reshape(shape).sum(axis=(1, 3))
        image = np.divide(total, count, out=np.full((h, w), np.nan), where=count > 0)
        mask = count == binning ** 2
    return image, mask, abs(np.linalg.det(cd)) * binning ** 2


def _demo():
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:256, :256]
    disk = (xx - 128) ** 2 + (yy - 128) ** 2 < 116 ** 2
    truth = disk & (((xx - 88) / 28) ** 2 + ((yy - 137) / 42) ** 2 < 1)
    active = disk & ((xx - 177) ** 2 + (yy - 99) ** 2 < 20 ** 2)
    intensity = np.full(disk.shape, 100.)
    intensity[truth], intensity[active] = 20., 250.
    intensity = rng.poisson(intensity).astype(float)
    intensity[~disk] = np.nan
    return intensity, disk, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fits", nargs="?", help="full-disk AIA FITS")
    parser.add_argument("--demo", action="store_true", help="Синтетический пример")
    parser.add_argument("--method", choices=["spoca", "spoca2", "fcm"], default="spoca2")
    parser.add_argument("--clusters", type=int, help="По умолчанию: 3 для spoca/spoca2, 4 для fcm")
    parser.add_argument("--bin", type=int, default=4, dest="binning")
    parser.add_argument("--min-area", type=int, default=0, help="Минимальная площадь CH в пикселях после binning")
    parser.add_argument("--eta-scale", type=float, default=1.0,
                        help="Множитель eta для spoca/spoca2 (по умолчанию: 1)")
    parser.add_argument("--output", default="spoca_result.npz")
    parser.add_argument("--plot", help="Путь к PNG с результатом")
    args = parser.parse_args()
    truth = None
    if args.demo:
        image, mask, truth = _demo()
        pixel_area = np.nan
    elif args.fits:
        image, mask, pixel_area = read_aia_fits(args.fits, args.binning)
        warnings.warn("FITS прочитан без limb-brightening correction и aia_prep. "
                      "Перед научным использованием нужна подготовка изображения.")
    else:
        parser.error("Укажите image.fits или --demo.")
    clusters = args.clusters if args.clusters is not None else (4 if args.method == "fcm" else 3)
    result = segment(image, mask, method=args.method, n_clusters=clusters,
                     min_area=args.min_area, eta_scale=args.eta_scale)
    saved = {k: v for k, v in result.items() if v is not None}
    np.savez_compressed(args.output, **saved, pixel_area_arcsec2=pixel_area)
    print(f"Сохранено: {Path(args.output).resolve()}")
    print(f"Итераций: {result['iterations']}; сходимость: {result['converged']}")
    if truth is not None:
        detected = result["ch_mask"]
        iou = np.count_nonzero(truth & detected) / np.count_nonzero(truth | detected)
        print(f"IoU на синтетической CH: {iou:.4f}")
    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(np.sqrt(np.maximum(image, 0)), origin="lower", cmap="gray")
        axes[0].set_title("Input: sqrt intensity")
        axes[1].imshow(np.ma.masked_where(~result["valid_mask"], result["semantic_map"]),
                       origin="lower", cmap="viridis", vmin=0, vmax=2)
        axes[1].set_title("CH=0, QS=1, AR=2 (candidates)")
        axes[2].imshow(result["membership"][0], origin="lower", vmin=0, vmax=1, cmap="magma")
        axes[2].contour(result["ch_mask"], levels=[.5], colors="cyan", linewidths=.8)
        axes[2].set_title("CH membership + cleaned contour")
        for ax in axes:
            ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
