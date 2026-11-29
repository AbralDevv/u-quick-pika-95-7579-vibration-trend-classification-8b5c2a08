import bisect
import json
import math
import os


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n & 1 else 0.5 * (s[m - 1] + s[m])


def percentile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def mad_sigma(vals, center=None):
    if len(vals) < 2:
        return 0.0
    c = median(vals) if center is None else center
    return 1.4826 * median([abs(v - c) for v in vals])


def huber_loss(residuals, delta):
    total = 0.0
    d = max(delta, 1e-4)
    for r in residuals:
        ar = abs(r)
        if ar <= d:
            total += 0.5 * ar * ar
        else:
            total += d * (ar - 0.5 * d)
    return total


def detect_active_indices(ts, ys):
    """Separate active readings from low inactive-floor readings in log space."""
    n = len(ys)
    if n < 4:
        return list(range(n))

    sy = sorted(ys)
    y_min, y_max = sy[0], sy[-1]
    if y_max - y_min < 1.1:
        return list(range(n))

    # Collect candidate thresholds from largest adjacent log-gaps and density valleys
    cands = []
    gaps = []
    for k in range(n - 1):
        g = sy[k + 1] - sy[k]
        if g >= 0.35:
            gaps.append((g, 0.5 * (sy[k] + sy[k + 1])))
    gaps.sort(reverse=True)
    for g, thr in gaps[:8]:
        cands.append((thr, g))

    if n >= 25 and (y_max - y_min) >= 1.2:
        nb = min(80, max(20, int((y_max - y_min) / 0.12)))
        step = (y_max - y_min) / nb
        counts = [0] * nb
        for v in ys:
            bi = int((v - y_min) / step)
            if bi >= nb:
                bi = nb - 1
            counts[bi] += 1
        smooth = [0.0] * nb
        for i in range(nb):
            c_l = counts[i - 1] if i > 0 else counts[i]
            c_r = counts[i + 1] if i + 1 < nb else counts[i]
            smooth[i] = 0.25 * c_l + 0.5 * counts[i] + 0.25 * c_r
        modes = []
        min_peak = max(1.5, 0.025 * n)
        for i in range(nb):
            l_ok = (i == 0) or (smooth[i] >= smooth[i - 1])
            r_ok = (i == nb - 1) or (smooth[i] > smooth[i + 1])
            if l_ok and r_ok and smooth[i] >= min_peak:
                modes.append(i)
        for a in range(len(modes)):
            for b in range(a + 1, len(modes)):
                m1, m2 = modes[a], modes[b]
                if (m2 - m1) * step < 1.1:
                    continue
                vbin = min(range(m1, m2 + 1), key=lambda idx: smooth[idx])
                if smooth[vbin] <= 0.22 * min(smooth[m1], smooth[m2]):
                    thr = y_min + (vbin + 0.5) * step
                    cands.append((thr, 0.0))

    # Deduplicate candidate thresholds
    cands.sort(key=lambda x: x[0])
    uniq_cands = []
    for thr, g in cands:
        if not uniq_cands or abs(thr - uniq_cands[-1][0]) > 0.05:
            uniq_cands.append([thr, g])
        elif g > uniq_cands[-1][1]:
            uniq_cands[-1] = [thr, g]

    best_valid = None  # (priority, score, thr, act_indices)
    for thr, _ in uniq_cands:
        states = [1 if v >= thr else 0 for v in ys]
        lo_vals = [v for v, s in zip(ys, states) if s == 0]
        hi_vals = [v for v, s in zip(ys, states) if s == 1]
        if not lo_vals or not hi_vals:
            continue

        # Protect against isolated upward glitches pretending to be the active cluster
        has_consec_h = any(states[i] == 1 and states[i + 1] == 1 for i in range(n - 1))
        if not ((len(hi_vals) >= 2 and has_consec_h) or (len(hi_vals) >= 5 and len(hi_vals) >= 0.20 * n)):
            continue

        lo_s = sorted(lo_vals)
        hi_s = sorted(hi_vals)
        med_l = percentile(lo_s, 0.5)
        med_h = percentile(hi_s, 0.5)
        p80_l = percentile(lo_s, 0.80)
        p20_h = percentile(hi_s, 0.20)
        local_gap = hi_s[0] - lo_s[-1]
        sep_med = med_h - med_l
        sep_core = p20_h - p80_l
        valley_frac = sum(1 for v in ys if abs(v - thr) <= 0.22) / n

        # Single low reading: only treat as floor if extreme drop (>= 20x)
        if len(lo_vals) == 1 and (p20_h - med_l) < 3.0:
            continue

        trans = sum(1 for i in range(n - 1) if states[i] != states[i + 1])
        hi_ts = [t for t, s in zip(ts, states) if s == 1]
        hi_span = hi_ts[-1] - hi_ts[0]

        is_non_upward = (
            trans >= 3
            or (trans == 2 and states[0] == 1 and states[-1] == 1)
            or (trans == 1 and states[0] == 1 and states[-1] == 0)
        )
        is_single_up = (trans == 1 and states[0] == 0 and states[-1] == 1)
        is_single_bump = (trans == 2 and states[0] == 0 and states[-1] == 0)

        valid = False
        priority = 0
        if is_non_upward:
            if sep_med >= 1.25 and (p20_h - med_l) >= 1.15 and (local_gap >= 0.35 or valley_frac <= 0.05):
                valid = True
                priority = 2
        elif is_single_up:
            if sep_med >= 2.30 and sep_core >= 1.80 and (local_gap >= 1.20 or valley_frac <= 0.03):
                valid = True
                priority = 1
            elif sep_med >= 1.80 and (local_gap >= 1.00 or valley_frac <= 0.03) and hi_span < 14.0 and len(hi_vals) > 5:
                valid = True
                priority = 1
        elif is_single_bump:
            if sep_med >= 2.30 and sep_core >= 1.80 and (local_gap >= 1.20 or valley_frac <= 0.03):
                valid = True
                priority = 1

        if valid:
            score = local_gap + 0.55 * sep_core + 0.20 * sep_med - 2.0 * valley_frac
            cand_key = (priority, score)
            if best_valid is None or cand_key > (best_valid[0], best_valid[1]):
                act_idx = [i for i, s in enumerate(states) if s == 1]
                best_valid = (priority, score, thr, act_idx)

    if best_valid is None:
        return list(range(n))
    return best_valid[3]


def detect_glitches(act_t, act_y):
    """Identify isolated single-reading glitches while preserving multi-point departures."""
    m = len(act_y)
    glitches = [False] * m
    if m < 5:
        return glitches

    diffs = [abs(act_y[i] - act_y[i - 1]) for i in range(1, m)]
    sigma_diff = max(median(diffs) / (math.sqrt(2.0) * 0.6745), 0.025)

    for i in range(m):
        if 0 < i < m - 1:
            dl = act_y[i] - act_y[i - 1]
            dr = act_y[i] - act_y[i + 1]
            # Must spike away from both immediate neighbors in the same direction
            if dl * dr <= 0.0:
                continue
            min_jump = min(abs(dl), abs(dr))
            if min_jump < max(4.5 * sigma_diff, 0.40):
                continue
            # Neighbors should broadly agree relative to the excursion
            if abs(act_y[i + 1] - act_y[i - 1]) > 0.55 * min_jump:
                continue
            lo = max(0, i - 3)
            hi = min(m, i + 4)
            nbrs = [act_y[j] for j in range(lo, hi) if j != i]
            med_n = median(nbrs)
            mad_n = max(mad_sigma(nbrs, med_n), sigma_diff)
            if abs(act_y[i] - med_n) > max(5.0 * mad_n, 0.45):
                glitches[i] = True
        elif i == 0:
            nbrs = act_y[1:min(m, 5)]
            med_n = median(nbrs)
            mad_n = max(mad_sigma(nbrs, med_n), sigma_diff)
            if abs(act_y[0] - med_n) > max(5.5 * mad_n, 0.60) and abs(act_y[0] - act_y[1]) > max(5.0 * mad_n, 0.55):
                glitches[0] = True
        else:  # i == m - 1
            nbrs = act_y[max(0, m - 5):m - 1]
            med_n = median(nbrs)
            mad_n = max(mad_sigma(nbrs, med_n), sigma_diff)
            # Only flag last point if isolated from its immediate predecessor too
            if abs(act_y[m - 1] - med_n) > max(5.5 * mad_n, 0.60) and abs(act_y[m - 1] - act_y[m - 2]) > max(5.0 * mad_n, 0.55):
                glitches[m - 1] = True
    return glitches


def build_time_bins(ct, cy):
    """Collapse dense sampling bursts into time-representative bins."""
    n = len(ct)
    span = ct[-1] - ct[0]
    dt_bin = max(0.35, min(1.0, span / 400.0))
    bt = []
    by = []
    i = 0
    while i < n:
        t_start = ct[i]
        j = i + 1
        while j < n and ct[j] - t_start <= dt_bin:
            j += 1
        bt.append(median(ct[i:j]))
        by.append(median(cy[i:j]))
        i = j
    return bt, by


def ar1_vif(bt, res):
    """Bartlett variance inflation factor from lag-1 residual autocorrelation."""
    xs = []
    ys = []
    for i in range(1, len(res)):
        if bt[i] - bt[i - 1] <= 5.0:
            xs.append(res[i - 1])
            ys.append(res[i])
    if len(xs) < 6:
        return 1.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    if dx <= 1e-12 or dy <= 1e-12:
        return 1.0
    rho = num / math.sqrt(dx * dy)
    rho = max(0.0, min(0.82, rho))
    return (1.0 + rho) / (1.0 - rho)


def valid_onset_bounds(act_t):
    """Return [t_lo, t_hi] where confirmed-change pre/post minimums can hold."""
    m = len(act_t)
    t_first = act_t[0]
    t_last = act_t[-1]
    # Strictly before onset: >= 6 active readings spanning >= 10d
    # Wait: pre_t[-1] - t_first >= 9.5 and onset - t_first >= 10.0
    t_lo = None
    for i in range(6, m - 6):
        # Splitting between act_t[i-1] and act_t[i]
        pre_span = act_t[i - 1] - t_first
        t_mid = 0.5 * (act_t[i - 1] + act_t[i])
        if pre_span >= 9.2 and (t_mid - t_first) >= 9.8:
            t_lo = t_mid
            break
    t_hi = None
    for i in range(m - 7, 5, -1):
        post_span = t_last - act_t[i]
        t_mid = 0.5 * (act_t[i - 1] + act_t[i])
        if post_span >= 13.0 and (t_last - t_mid) >= 13.5:
            t_hi = t_mid
            break
    if t_lo is None or t_hi is None or t_lo > t_hi:
        return None
    return (t_lo, t_hi)


def check_onset_counts(act_t, onset):
    """Verify confirmed-change pre/post count and span constraints for a given onset."""
    idx = bisect.bisect_left(act_t, onset)
    m = len(act_t)
    if idx < 6 or (m - idx) < 7:
        return False
    pre_span = act_t[idx - 1] - act_t[0]
    post_span = act_t[-1] - act_t[idx]
    if pre_span < 9.2 or (onset - act_t[0]) < 9.8:
        return False
    if post_span < 13.0 or (act_t[-1] - onset) < 13.5:
        return False
    return True


def has_inactive_before(raw_ts, act_mask, t_prev_act, t_first_elev):
    """Check if an inactive period (floor readings or >= 4d gap) immediately precedes t_first_elev."""
    if t_first_elev - t_prev_act >= 4.0:
        return True
    lo = bisect.bisect_right(raw_ts, t_prev_act)
    hi = bisect.bisect_left(raw_ts, t_first_elev)
    inact_ts = [raw_ts[k] for k in range(lo, hi) if not act_mask[k]]
    if len(inact_ts) >= 2 and (inact_ts[-1] - inact_ts[0]) >= 0.4:
        return True
    if len(inact_ts) >= 1 and (t_first_elev - t_prev_act) >= 0.8:
        return True
    return False


def recurring_high_level_check(pre_y, post_level, post_y, sigma_ref):
    """
    Detect if pre-onset has recurring multi-modal operating regimes and check whether
    the post-onset elevation genuinely exceeds the recurring operating envelope.
    Returns (passes, eff_sigma, is_bimodal_coshift).
    """
    n_pre = len(pre_y)
    if n_pre < 10:
        return True, sigma_ref, False
    sp = sorted(pre_y)
    p15 = percentile(sp, 0.15)
    p50 = percentile(sp, 0.50)
    p85 = percentile(sp, 0.85)
    spread = p85 - p15

    # Check if pre_y actually visits a recurring high level (>= 2 separated episodes near p85)
    if spread >= 0.22:
        hi_thr = p50 + 0.45 * (p85 - p50)
        episodes = 0
        in_ep = False
        hi_count = 0
        for v in pre_y:
            if v >= hi_thr:
                hi_count += 1
                if not in_ep:
                    episodes += 1
                    in_ep = True
            else:
                in_ep = False
        if episodes >= 2 and hi_count >= max(4, int(0.15 * n_pre)):
            lo_pts = [v for v in pre_y if v < hi_thr]
            hi_pts = [v for v in pre_y if v >= hi_thr]
            within_sig = max(0.5 * (mad_sigma(lo_pts) + mad_sigma(hi_pts)), 0.025)
            sp_post = sorted(post_y)
            post_p20 = percentile(sp_post, 0.20)
            post_p85 = percentile(sp_post, 0.85)
            upper_shift = post_p85 - p85
            lower_shift = post_p20 - p15
            above_hi = post_level - p85
            eff_s = min(sigma_ref, max(within_sig, 0.03))
            coshift = (
                upper_shift >= max(0.15, 3.0 * within_sig)
                and lower_shift >= max(0.15, 3.0 * within_sig)
                and within_sig < 0.55 * spread
            )
            if upper_shift >= max(0.15, 2.2 * within_sig):
                return True, eff_s, coshift
            if lower_shift >= max(0.15, 2.2 * within_sig) and upper_shift >= 0.08:
                return True, eff_s, coshift
            if above_hi >= max(0.16, 2.5 * within_sig):
                return True, eff_s, coshift
            return False, sigma_ref, False
    return True, sigma_ref, False


def theil_sen_slope(ts, ys):
    """Robust Theil-Sen median slope over pairs separated by meaningful time."""
    n = len(ts)
    if n < 2:
        return 0.0
    # Subsample if large to keep O(K^2) fast
    if n > 80:
        step = n / 80.0
        idxs = [int(k * step) for k in range(80)]
        if idxs[-1] != n - 1:
            idxs[-1] = n - 1
        ts = [ts[i] for i in idxs]
        ys = [ys[i] for i in idxs]
        n = len(ts)
    span = ts[-1] - ts[0]
    min_dt = max(0.5, 0.08 * span)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dt = ts[j] - ts[i]
            if dt >= min_dt:
                slopes.append((ys[j] - ys[i]) / dt)
    if not slopes:
        for i in range(n):
            for j in range(i + 1, n):
                dt = ts[j] - ts[i]
                if dt > 1e-6:
                    slopes.append((ys[j] - ys[i]) / dt)
    return median(slopes) if slopes else 0.0


def ols_slope_tstat(ts, ys, vif):
    """OLS slope and AR(1)-adjusted t-statistic."""
    n = len(ts)
    if n < 3:
        return 0.0, 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    stt = sum((t - mt) ** 2 for t in ts)
    if stt <= 1e-12:
        return 0.0, 0.0
    sty = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    slope = sty / stt
    res = [y - (my + slope * (t - mt)) for t, y in zip(ts, ys)]
    s2 = sum(r * r for r in res) / max(1, n - 2)
    # Also guard with robust scale so heavy outliers don't distort t-stat either way
    rob_s = mad_sigma(res)
    eff_s = max(math.sqrt(s2), rob_s, 0.015)
    se = eff_s * math.sqrt(vif / stt)
    return slope, (slope / se if se > 1e-12 else 0.0)


def fit_hinge_lin_amp(bt, by, t0, power, delta_h):
    """
    Fit log-space model of amplitude rise: y(t) = b0 + ln(1 + c * max(0, t - t0)^p), c >= 0,
    using Huber IRLS Gauss-Newton. power=1 is linear in amplitude; power=2 is quadratic.
    """
    n = len(bt)
    us = [0.0 if t <= t0 else ((t - t0) ** power) for t in bt]
    pre_y = [y for t, y in zip(bt, by) if t <= t0]
    b0 = median(pre_y) if pre_y else by[0]
    post_pairs = [(u, y) for u, y in zip(us, by) if u > 0.0]
    if not post_pairs:
        res = [y - b0 for y in by]
        return huber_loss(res, delta_h), b0, 0.0, [b0] * n
    end_y = median([y for _, y in post_pairs[max(0, len(post_pairs) - 4):]])
    u_max = post_pairs[-1][0]
    c = max(1e-6, (math.exp(max(0.05, min(8.0, end_y - b0))) - 1.0) / max(u_max, 1e-6))

    for _ in range(10):
        h11 = h12 = h22 = g1 = g2 = 0.0
        for u, y in zip(us, by):
            cu = c * u
            pred = b0 + math.log(1.0 + cu)
            r = y - pred
            ar = abs(r)
            w = 1.0 if ar <= delta_h else (delta_h / ar)
            j2 = u / (1.0 + cu)
            h11 += w
            h12 += w * j2
            h22 += w * j2 * j2
            g1 += w * r
            g2 += w * j2 * r
        det = h11 * h22 - h12 * h12
        if det <= 1e-18:
            break
        db = (h22 * g1 - h12 * g2) / det
        dc = (-h12 * g1 + h11 * g2) / det
        step = 1.0
        while c + step * dc < 0.0 and step > 1e-4:
            step *= 0.5
        b0 += step * db
        c = max(0.0, c + step * dc)
        if abs(step * db) < 1e-5 and abs(step * dc) < 1e-7 * max(1.0, c):
            break

    yhat = [b0 + math.log(1.0 + c * u) for u in us]
    res = [y - yh for y, yh in zip(by, yhat)]
    return huber_loss(res, delta_h), b0, c, yhat


def fit_two_stage_hinge(bt, by, t0, t1, delta_h):
    """
    Fit continuous 2-stage rise: b0 (t<=t0), slope s1>=0 on [t0,t1], slope s2>=0 on [t1,end].
    """
    n = len(bt)
    dt01 = t1 - t0
    if dt01 <= 1.0:
        return float("inf"), 0.0, 0.0, 0.0, list(by)
    g1 = [0.0 if t <= t0 else (t - t0 if t <= t1 else dt01) for t in bt]
    g2 = [0.0 if t <= t1 else (t - t1) for t in bt]
    w = [1.0] * n
    b0 = s1 = s2 = 0.0
    for _ in range(3):
        # 3x3 normal equations for (b0, s1, s2)
        a00 = a01 = a02 = a11 = a12 = a22 = 0.0
        rhs0 = rhs1 = rhs2 = 0.0
        for wi, x1, x2, y in zip(w, g1, g2, by):
            a00 += wi
            a01 += wi * x1
            a02 += wi * x2
            a11 += wi * x1 * x1
            a12 += wi * x1 * x2
            a22 += wi * x2 * x2
            rhs0 += wi * y
            rhs1 += wi * x1 * y
            rhs2 += wi * x2 * y
        # Solve 3x3 symmetric system via Cramer/Gaussian elimination
        mat = [
            [a00, a01, a02, rhs0],
            [a01, a11, a12, rhs1],
            [a02, a12, a22, rhs2],
        ]
        ok = True
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
            if abs(mat[piv][col]) < 1e-14:
                ok = False
                break
            mat[col], mat[piv] = mat[piv], mat[col]
            div = mat[col][col]
            for j in range(col, 4):
                mat[col][j] /= div
            for r in range(3):
                if r != col:
                    fac = mat[r][col]
                    for j in range(col, 4):
                        mat[r][j] -= fac * mat[col][j]
        if not ok:
            return float("inf"), 0.0, 0.0, 0.0, list(by)
        b0, s1, s2 = mat[0][3], mat[1][3], mat[2][3]
        if s1 < 0.0 or s2 < 0.0:
            return float("inf"), 0.0, 0.0, 0.0, list(by)
        for i in range(n):
            r = abs(by[i] - (b0 + s1 * g1[i] + s2 * g2[i]))
            w[i] = 1.0 if r <= delta_h else (delta_h / r)
    yhat = [b0 + s1 * x1 + s2 * x2 for x1, x2 in zip(g1, g2)]
    res = [y - yh for y, yh in zip(by, yhat)]
    return huber_loss(res, delta_h), b0, s1, s2, yhat


def bic_score(loss, nb, extra_df):
    """Scale-invariant BIC-style score from Huber loss."""
    return nb * math.log(max(loss / max(nb, 1), 1e-12)) + extra_df * math.log(max(nb, 2))


def fit_linear_basis(g, by, delta_h):
    """Fit y ~ b0 + c * g (c >= 0) with 3 iterations of Huber IRLS."""
    n = len(by)
    w = [1.0] * n
    b0 = c = 0.0
    for _ in range(3):
        sw = sum(w)
        sg = sum(wi * gi for wi, gi in zip(w, g))
        sg2 = sum(wi * gi * gi for wi, gi in zip(w, g))
        sy = sum(wi * yi for wi, yi in zip(w, by))
        sgy = sum(wi * gi * yi for wi, gi, yi in zip(w, g, by))
        det = sw * sg2 - sg * sg
        if det <= 1e-18:
            b0 = sy / max(sw, 1e-12)
            c = 0.0
        else:
            b0 = (sg2 * sy - sg * sgy) / det
            c = (sw * sgy - sg * sy) / det
            if c < 0.0:
                c = 0.0
                b0 = sy / max(sw, 1e-12)
        for i in range(n):
            r = abs(by[i] - (b0 + c * g[i]))
            w[i] = 1.0 if r <= delta_h else (delta_h / r)
    yhat = [b0 + c * gi for gi in g]
    res = [yi - yh for yi, yh in zip(by, yhat)]
    return huber_loss(res, delta_h), b0, c, yhat


def fit_hinge_power(bt, by, t0, power, delta_h):
    """Fit f(t) = b0 (t <= t0), b0 + s * (t - t0)^p (t > t0), s >= 0."""
    g = [0.0 if t <= t0 else ((t - t0) ** power) for t in bt]
    return fit_linear_basis(g, by, delta_h)


def fit_step_slope(bt, by, t0, delta_h):
    """Fit f(t) = b0 (t < t0), b0 + a + s*(t - t0) (t >= t0) with a >= 0, s >= 0."""
    pre_y = [y for t, y in zip(bt, by) if t < t0]
    post_t = [t - t0 for t in bt if t >= t0]
    post_y = [y for t, y in zip(bt, by) if t >= t0]
    if not pre_y or len(post_t) < 2:
        return float("inf"), 0.0, 0.0, 0.0, list(by)
    b0 = median(pre_y)
    m = len(post_t)
    w = [1.0] * m
    a, s = 0.0, 0.0
    for _ in range(3):
        sw = sum(w)
        su = sum(wi * ui for wi, ui in zip(w, post_t))
        su2 = sum(wi * ui * ui for wi, ui in zip(w, post_t))
        sy = sum(wi * (yi - b0) for wi, yi in zip(w, post_y))
        suy = sum(wi * ui * (yi - b0) for wi, ui, yi in zip(w, post_t, post_y))
        det = sw * su2 - su * su
        if det <= 1e-18:
            a = max(0.0, sy / max(sw, 1e-12))
            s = 0.0
        else:
            a = (su2 * sy - su * suy) / det
            s = (sw * suy - su * sy) / det
            if a < 0.0:
                a = 0.0
                s = max(0.0, suy / max(su2, 1e-12))
            elif s < 0.0:
                s = 0.0
                a = max(0.0, sy / max(sw, 1e-12))
        for i in range(m):
            r = abs((post_y[i] - b0) - (a + s * post_t[i]))
            w[i] = 1.0 if r <= delta_h else (delta_h / r)
    yhat = [b0 if t < t0 else (b0 + a + s * (t - t0)) for t in bt]
    res = [yi - yh for yi, yh in zip(by, yhat)]
    return huber_loss(res, delta_h), b0, a, s, yhat


def fit_ramp_plateau(bt, by, t0, t1, delta_h):
    """Fit f(t) = b0 (t <= t0), linear ramp to b1 on [t0, t1], b1 (t >= t1) with b1 >= b0."""
    if t1 <= t0 + 1e-9:
        g = [0.0 if t < t0 else 1.0 for t in bt]
    else:
        inv = 1.0 / (t1 - t0)
        g = [0.0 if t <= t0 else (1.0 if t >= t1 else (t - t0) * inv) for t in bt]
    loss, b0, d, yhat = fit_linear_basis(g, by, delta_h)
    return loss, b0, b0 + d, yhat


def downsample_bins(bt, by, max_n=220):
    """Merge adjacent bins when nb > max_n to keep IRLS model fitting fast on long series."""
    n = len(bt)
    if n <= max_n:
        return bt, by
    ft = []
    fy = []
    for k in range(max_n):
        a = (k * n) // max_n
        b = ((k + 1) * n) // max_n
        if b <= a:
            continue
        ft.append(median(bt[a:b]))
        fy.append(median(by[a:b]))
    return ft, fy


def refine_step_onset(ct, cy, act_t, approx_t0, b0, b1, delta_h, window=10.0, max_t=None):
    """Refine abrupt step onset on unbinned clean active readings near approx_t0."""
    n = len(ct)
    lo = bisect.bisect_left(ct, approx_t0 - window)
    hi_t = approx_t0 + window if max_t is None else min(approx_t0 + window, max_t)
    hi = bisect.bisect_right(ct, hi_t)
    lo = max(1, lo)
    hi = min(n - 1, hi)
    if lo > hi:
        return approx_t0

    # Time-weighted step loss around [lo..hi] using fixed pre/post levels b0, b1
    best_k = None
    best_loss = float("inf")
    sub_lo = max(0, lo - 4)
    sub_hi = min(n, hi + 5) if max_t is None else min(n, bisect.bisect_right(ct, max_t))
    if sub_hi <= lo:
        return approx_t0
    hi = min(hi, sub_hi - 1)
    loss0 = []
    loss1 = []
    for i in range(sub_lo, sub_hi):
        dt_l = min(ct[i] - ct[i - 1], 2.0) if i > 0 else 0.5
        dt_r = min(ct[i + 1] - ct[i], 2.0) if i + 1 < n else 0.5
        w = max(0.05, 0.5 * (dt_l + dt_r))
        r0 = abs(cy[i] - b0)
        r1 = abs(cy[i] - b1)
        l0 = (0.5 * r0 * r0 if r0 <= delta_h else delta_h * (r0 - 0.5 * delta_h)) * w
        l1 = (0.5 * r1 * r1 if r1 <= delta_h else delta_h * (r1 - 0.5 * delta_h)) * w
        loss0.append(l0)
        loss1.append(l1)

    pref0 = [0.0]
    for v in loss0:
        pref0.append(pref0[-1] + v)
    suff1 = [0.0] * (len(loss1) + 1)
    for j in range(len(loss1) - 1, -1, -1):
        suff1[j] = suff1[j + 1] + loss1[j]

    for k in range(lo, hi + 1):
        t_mid = 0.5 * (ct[k - 1] + ct[k])
        if not check_onset_counts(act_t, t_mid):
            continue
        rel = k - sub_lo
        tot = pref0[rel] + suff1[rel]
        if tot < best_loss:
            best_loss = tot
            best_k = k
    if best_k is None:
        return approx_t0
    return 0.5 * (ct[best_k - 1] + ct[best_k])


def check_rule_c(raw_ts, act_mask, act_t, act_y, glitches):
    """
    Exact Rule C check for insufficient_data:
    Clear upward departure only at the very end with 2..5 elevated active readings
    (glitches excluded), last_active - midpoint(last_pre_active, first_elev_active) < 7d
    using full active timestamps before removing glitches.
    Excludes restart transients, return to earlier high regime, lone glitches.
    """
    m = len(act_t)
    clean_idx = [i for i in range(m) if not glitches[i]]
    nc = len(clean_idx)
    if nc < 10:
        return False

    # Estimate baseline from everything except the last 5 clean points
    base_y = [act_y[i] for i in clean_idx[:-5]]
    b0 = median(base_y)
    diffs = [abs(base_y[k] - base_y[k - 1]) for k in range(1, len(base_y))]
    sigma_diff = max(median(diffs) / (math.sqrt(2.0) * 0.6745), 0.02) if diffs else 0.03
    sigma_pre = max(mad_sigma(base_y, b0), sigma_diff, 0.025)

    # Walk backwards from the end of clean_idx to find the actual contiguous elevated tail
    # Use a threshold midway between clear noise and meaningful jump
    elev_thr = b0 + max(0.16, 2.5 * sigma_pre)
    k_elev = 0
    for pos in range(nc - 1, -1, -1):
        if act_y[clean_idx[pos]] >= elev_thr:
            k_elev += 1
        else:
            break

    # Must be strictly 2 to 5 elevated clean active readings at the very end
    if k_elev < 2 or k_elev > 5:
        return False

    tail_clean = clean_idx[nc - k_elev:]
    pre_clean = clean_idx[:nc - k_elev]
    if len(pre_clean) < 8:
        return False

    first_elev_act = tail_clean[0]
    if first_elev_act <= 0:
        return False

    # Exact Rule C time calculation using FULL active timestamps before removing glitches
    t_last_pre = act_t[first_elev_act - 1]
    t_first_elev = act_t[first_elev_act]
    t_mid = 0.5 * (t_last_pre + t_first_elev)
    t_last_act = act_t[-1]
    if (t_last_act - t_mid) >= 7.0:
        return False

    pre_vals = [act_y[i] for i in pre_clean]
    tail_vals = [act_y[i] for i in tail_clean]
    b_pre = median(pre_vals)
    sig_pre = max(mad_sigma(pre_vals, b_pre), sigma_diff, 0.025)

    # Also check recent pre-departure baseline (last 25 days before tail) to avoid mild drift
    t_recent_cut = t_last_pre - 25.0
    rec_vals = [act_y[i] for i in pre_clean if act_t[i] >= t_recent_cut]
    b_rec = median(rec_vals) if len(rec_vals) >= 4 else b_pre

    tail_med = median(tail_vals)
    tail_min = min(tail_vals)
    if (tail_med - b_pre) < max(0.22, 3.5 * sig_pre):
        return False
    if (tail_med - b_rec) < max(0.20, 3.0 * sig_pre):
        return False
    if (tail_min - b_pre) < max(0.15, 2.2 * sig_pre):
        return False

    # Exclude return to an earlier high regime
    sp_pre = sorted(pre_vals)
    pre_p85 = percentile(sp_pre, 0.85)
    near_tail = sum(1 for v in pre_vals if v >= tail_med - max(0.12, 1.5 * sig_pre))
    if near_tail >= max(4, int(0.10 * len(pre_vals))) or pre_p85 >= tail_med - max(0.08, 1.0 * sig_pre):
        return False

    # Exclude restart transient immediately following an inactive period
    if has_inactive_before(raw_ts, act_mask, t_last_pre, t_first_elev):
        # A restart transient starts near its peak and decays substantially back toward b_pre
        peak_val = max(tail_vals)
        peak_idx = tail_vals.index(peak_val)
        elev_pk = max(peak_val - b_pre, 1e-6)
        decay_frac = (peak_val - tail_vals[-1]) / elev_pk
        is_decaying = (
            peak_idx <= 1
            and decay_frac >= 0.30
            and (peak_val - tail_vals[-1]) >= max(0.14, 2.0 * sig_pre)
        )
        if is_decaying:
            return False

    return True


def classify_series(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None

    ys = [math.log(v) for v in vs]
    act_indices = detect_active_indices(ts, ys)
    act_mask = [False] * n
    for i in act_indices:
        act_mask[i] = True

    act_t = [ts[i] for i in act_indices]
    act_y = [ys[i] for i in act_indices]
    m = len(act_t)

    # Rules A and B (evaluated on all active readings before glitch removal)
    if m < 15 or (act_t[-1] - act_t[0]) < 14.0:
        return "insufficient_data", None

    glitches = detect_glitches(act_t, act_y)
    ct = [act_t[i] for i in range(m) if not glitches[i]]
    cy = [act_y[i] for i in range(m) if not glitches[i]]
    if len(ct) < 10:
        return "insufficient_data", None

    # Time-binned clean series (eliminates sampling burst bias and ensures fast runtime)
    bt, by = build_time_bins(ct, cy)
    nb = len(bt)

    # Local noise scale from bin differences
    b_diffs = [abs(by[i] - by[i - 1]) for i in range(1, nb) if bt[i] - bt[i - 1] <= 7.0]
    if not b_diffs:
        b_diffs = [abs(by[i] - by[i - 1]) for i in range(1, nb)]
    diff_sigma = max(median(b_diffs) / (math.sqrt(2.0) * 0.6745), 0.02) if b_diffs else 0.03
    delta_h = max(0.08, 1.5 * diff_sigma)

    # H0: constant baseline
    b0_null = median(by)
    res_null = [y - b0_null for y in by]
    loss_null = huber_loss(res_null, delta_h)

    bounds = valid_onset_bounds(act_t)
    if bounds is None or nb < 10:
        if check_rule_c(ts, act_mask, act_t, act_y, glitches):
            return "insufficient_data", None
        return "no_change", None

    t_lo, t_hi = bounds
    valid_bins = [i for i in range(3, nb - 3) if t_lo <= 0.5 * (bt[i - 1] + bt[i]) <= t_hi]
    if not valid_bins:
        if check_rule_c(ts, act_mask, act_t, act_y, glitches):
            return "insufficient_data", None
        return "no_change", None

    # Prefix sums on binned series for O(1) candidate scans
    py1 = [0.0] * (nb + 1)
    py2 = [0.0] * (nb + 1)
    pt1 = [0.0] * (nb + 1)
    pt2 = [0.0] * (nb + 1)
    pty = [0.0] * (nb + 1)
    for i in range(nb):
        y = by[i]
        t = bt[i]
        py1[i + 1] = py1[i] + y
        py2[i + 1] = py2[i] + y * y
        pt1[i + 1] = pt1[i] + t
        pt2[i + 1] = pt2[i] + t * t
        pty[i + 1] = pty[i] + t * y

    def seg_sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0, 0.0
        s1 = py1[b] - py1[a]
        s2 = py2[b] - py2[a]
        mu = s1 / cnt
        return mu, max(0.0, s2 - mu * s1)

    # Downsampled proxy (<= 220 bins) for fast global IRLS model fitting on long series
    ft, fy = downsample_bins(bt, by, 220)
    nf = len(ft)
    t_end = bt[-1]

    # ---------- Model H1: Step & Finite-Ramp Plateau ----------
    step_cands = []
    for i in valid_bins:
        m0, sse0 = seg_sse(0, i)
        m1, sse1 = seg_sse(i, nb)
        if m1 > m0 + 0.08:
            step_cands.append((sse0 + sse1, i))
    step_cands.sort()

    best_h1 = None  # (bic, raw_loss, t0, t1, b0, b1, is_ramp)
    for _, i in step_cands[:12]:
        t0 = 0.5 * (bt[i - 1] + bt[i])
        loss, b0, b1, _ = fit_ramp_plateau(ft, fy, t0, t0, delta_h)
        if b1 > b0 + 0.10:
            sc = bic_score(loss, nf, 0.0)
            cand = (sc, loss, t0, t0, b0, b1, False)
            if best_h1 is None or cand[0] < best_h1[0]:
                best_h1 = cand

    # Finite-ramp plateau scan (plateau must cover >= max(7d, 35% of post-onset))
    grid_step = max(1, len(valid_bins) // 45)
    coarse_starts = valid_bins[::grid_step]
    if valid_bins[-1] not in coarse_starts:
        coarse_starts.append(valid_bins[-1])

    ramp_cands = []
    for i0 in coarse_starts:
        t0 = 0.5 * (bt[i0 - 1] + bt[i0])
        t_post = t_end - t0
        t1_max = t_end - max(7.0, 0.35 * t_post)
        if t1_max <= t0 + 1.5:
            continue
        i1_hi = bisect.bisect_right(bt, t1_max) - 1
        if i1_hi <= i0 + 1:
            continue
        i1_step = max(1, (i1_hi - i0) // 12)
        for i1 in range(i0 + 1, i1_hi + 1, i1_step):
            if nb - i1 < 4:
                continue
            m0, sse0 = seg_sse(0, i0)
            m2, sse2 = seg_sse(i1, nb)
            if m2 <= m0 + 0.12:
                continue
            t1 = bt[i1]
            inv = 1.0 / max(t1 - t0, 1e-6)
            sse_r = 0.0
            k_step = max(1, (i1 - i0) // 30)
            for k in range(i0, i1, k_step):
                pred = m0 + (m2 - m0) * max(0.0, min(1.0, (bt[k] - t0) * inv))
                d = by[k] - pred
                sse_r += d * d * k_step
            ramp_cands.append((sse0 + sse_r + sse2, i0, i1))
    ramp_cands.sort()

    for _, i0, i1 in ramp_cands[:10]:
        t0 = 0.5 * (bt[i0 - 1] + bt[i0])
        t1 = bt[i1]
        loss, b0, b1, _ = fit_ramp_plateau(ft, fy, t0, t1, delta_h)
        if b1 > b0 + 0.12:
            sc = bic_score(loss, nf, 2.0)
            cand = (sc, loss, t0, t1, b0, b1, True)
            if best_h1 is None or cand[0] < best_h1[0]:
                best_h1 = cand

    # Evaluate winning H1 on full (bt, by)
    if best_h1 is not None:
        _, _, t0_1, t1_1, _, _, is_r = best_h1
        loss_f, b0_f, b1_f, yhat_f = fit_ramp_plateau(bt, by, t0_1, t1_1, delta_h)
        best_h1 = (best_h1[0], loss_f, t0_1, t1_1, b0_f, b1_f, yhat_f, is_r)

    # ---------- Model H2: Sustained Rise (Lin-Amp, Exp, Slow-Amp, Quad, Step+Slope, 2-Stage) ----------
    hinge_cands = []
    tot_y = py1[nb]
    tot_y2 = py2[nb]
    for i in valid_bins:
        t0 = 0.5 * (bt[i - 1] + bt[i])
        n2 = nb - i
        su = (pt1[nb] - pt1[i]) - n2 * t0
        su2 = (pt2[nb] - pt2[i]) - 2.0 * t0 * (pt1[nb] - pt1[i]) + n2 * t0 * t0
        suy = (pty[nb] - pty[i]) - t0 * (py1[nb] - py1[i])
        det = nb * su2 - su * su
        if det <= 1e-12:
            continue
        s = (nb * suy - su * tot_y) / det
        if s <= 0.0:
            continue
        b0 = (su2 * tot_y - su * suy) / det
        sse = max(0.0, tot_y2 - b0 * tot_y - s * suy)
        hinge_cands.append((sse, i))
    hinge_cands.sort()

    best_h2 = None  # (bic, raw_loss, t0, b0, kind, extra)
    seen_t0 = set()
    eval_knots = [i for _, i in hinge_cands[:12]]
    for i in coarse_starts[::max(1, len(coarse_starts) // 20)]:
        if i not in eval_knots:
            eval_knots.append(i)

    def try_h2(sc, loss, t0, b0, kind, extra=None):
        nonlocal best_h2
        cand = (sc, loss, t0, b0, kind, extra)
        if best_h2 is None or cand[0] < best_h2[0]:
            best_h2 = cand

    def eval_h2_kind(arr_t, arr_y, n_arr, t0, kind, extra=None):
        dt_post = arr_t[-1] - t0
        if dt_post <= 1.0:
            return None
        if kind == "exp":
            l, b0, s, yh = fit_hinge_power(arr_t, arr_y, t0, 1.0, delta_h)
            return (bic_score(l, n_arr, 0.0), l, b0, yh) if s * dt_post >= 0.14 else None
        if kind == "lin_amp":
            l, b0, c, yh = fit_hinge_lin_amp(arr_t, arr_y, t0, 1.0, delta_h)
            return (bic_score(l, n_arr, 0.0), l, b0, yh) if math.log(1.0 + c * dt_post) >= 0.14 else None
        if kind == "slow_amp":
            l, b0, c, yh = fit_hinge_lin_amp(arr_t, arr_y, t0, 0.5, delta_h)
            return (bic_score(l, n_arr, 2.0), l, b0, yh) if math.log(1.0 + c * math.sqrt(dt_post)) >= 0.14 else None
        if kind == "quad_amp":
            l, b0, c, yh = fit_hinge_lin_amp(arr_t, arr_y, t0, 2.0, delta_h)
            return (bic_score(l, n_arr, 2.0), l, b0, yh) if math.log(1.0 + c * dt_post * dt_post) >= 0.14 else None
        if kind == "quad_log":
            l, b0, s, yh = fit_hinge_power(arr_t, arr_y, t0, 2.0, delta_h)
            return (bic_score(l, n_arr, 2.0), l, b0, yh) if s * dt_post * dt_post >= 0.14 else None
        if kind == "step_slope":
            l, b0, a, s, yh = fit_step_slope(arr_t, arr_y, t0, delta_h)
            return (bic_score(l, n_arr, 2.0), l, b0, yh) if (s * dt_post >= 0.12 and (a + s * dt_post) >= 0.16) else None
        if kind == "two_stage":
            t1 = extra
            l, b0, s1, s2, yh = fit_two_stage_hinge(arr_t, arr_y, t0, t1, delta_h)
            if l == float("inf"):
                return None
            if s1 * (t1 - t0) >= 0.08 and s2 * (arr_t[-1] - t1) >= 0.10:
                return (bic_score(l, n_arr, 3.0), l, b0, yh)
        return None

    for i in eval_knots:
        if i in seen_t0:
            continue
        seen_t0.add(i)
        t0 = 0.5 * (bt[i - 1] + bt[i])
        for kind in ("exp", "lin_amp", "slow_amp", "quad_amp", "quad_log", "step_slope"):
            res_k = eval_h2_kind(ft, fy, nf, t0, kind)
            if res_k is not None:
                try_h2(res_k[0], res_k[1], t0, res_k[2], kind)

    # Two-stage continuous rising hinge (slow->fast or fast->slowing still rising)
    ts_starts = coarse_starts[::max(1, len(coarse_starts) // 16)]
    if best_h2 is not None:
        for i0 in ts_starts:
            t0 = 0.5 * (bt[i0 - 1] + bt[i0])
            dt_post = t_end - t0
            if dt_post < 16.0:
                continue
            for frac in (0.15, 0.30, 0.50, 0.70):
                t1 = t0 + frac * dt_post
                res_k = eval_h2_kind(ft, fy, nf, t0, "two_stage", t1)
                if res_k is not None:
                    try_h2(res_k[0], res_k[1], t0, res_k[2], "two_stage", t1)

    # Two-pass coarse-to-fine zoom refinement around best H2 knot (handles 14d..3650d spans fast)
    if best_h2 is not None:
        best_kind = best_h2[4]
        best_extra = best_h2[5]
        coarse_dt = (bt[valid_bins[-1]] - bt[valid_bins[0]]) / max(1, len(eval_knots))
        for win in (max(18.0, 1.5 * coarse_dt), 10.0):
            center_t = best_h2[2]
            cands_loc = [i for i in valid_bins if abs(0.5 * (bt[i - 1] + bt[i]) - center_t) <= win]
            loc_step = max(1, len(cands_loc) // 24)
            for i in cands_loc[::loc_step]:
                t0 = 0.5 * (bt[i - 1] + bt[i])
                extra_use = best_extra
                if best_kind == "two_stage" and extra_use is not None and extra_use <= t0 + 2.0:
                    continue
                res_k = eval_h2_kind(ft, fy, nf, t0, best_kind, extra_use)
                if res_k is not None:
                    try_h2(res_k[0], res_k[1], t0, res_k[2], best_kind, extra_use)

        # Evaluate winning H2 on full (bt, by)
        res_full = eval_h2_kind(bt, by, nb, best_h2[2], best_h2[4], best_h2[5])
        if res_full is not None:
            best_h2 = (best_h2[0], res_full[1], best_h2[2], res_full[2], res_full[3], best_h2[4])
        else:
            best_h2 = None

    # ---------- Model H3: 3-Segment Spike & Recovery ----------
    # Build grid of <= 160 bin indices covering valid_bins and post-onset
    spike_grid_step = max(1, nb // 150)
    grid_idx = list(range(3, nb - 2, spike_grid_step))
    if nb - 2 not in grid_idx and nb - 2 > 3:
        grid_idx.append(nb - 2)
    valid_set_lo = valid_bins[0]
    valid_set_hi = valid_bins[-1]

    spike_cands = []
    for gi_pos, i in enumerate(grid_idx):
        if i < valid_set_lo or i > valid_set_hi:
            continue
        m0, sse0 = seg_sse(0, i)
        for j in grid_idx[gi_pos + 1:]:
            if nb - j < 2:
                continue
            m1, sse1 = seg_sse(i, j)
            if m1 <= m0 + 0.14:
                continue
            m2, sse2 = seg_sse(j, nb)
            if m2 >= m1 - 0.10:
                continue
            rec_frac = (m1 - m2) / max(m1 - m0, 1e-6)
            if rec_frac < 0.42:
                continue
            spike_cands.append((sse0 + sse1 + sse2, i, j))
    spike_cands.sort()

    best_h3 = None  # (loss, i, j, t0, b0, b1, b2, rec_frac, yhat)
    for _, i, j in spike_cands[:20]:
        t0 = 0.5 * (bt[i - 1] + bt[i])
        t1 = 0.5 * (bt[j - 1] + bt[j])
        if not check_onset_counts(act_t, t0):
            continue
        # Verify genuine multi-reading, multi-day elevation in unbinned clean readings
        c_lo = bisect.bisect_left(ct, t0)
        c_hi = bisect.bisect_left(ct, t1)
        elev_ct = ct[c_lo:c_hi]
        elev_cy = cy[c_lo:c_hi]
        rec_ct = ct[c_hi:]
        if len(elev_ct) < 3 or len(rec_ct) < 3 or len(by) - j < 3:
            continue
        elev_dur = elev_ct[-1] - elev_ct[0]
        rec_dur = rec_ct[-1] - rec_ct[0]
        if elev_dur < 1.3 and not (len(elev_ct) >= 4 and elev_dur >= 0.8):
            continue
        # Genuine recovery must span a meaningful multi-day stretch, not a brief end-of-series dip
        if rec_dur < 2.5 or (t_end - t1) < max(4.0, 0.18 * (t_end - t0)):
            continue

        pre_by = by[:i]
        elev_by = by[i:j]
        rec_by = by[j:]
        b0 = median(pre_by)
        b1 = median(elev_by)
        b2 = median(rec_by)
        if b1 <= b0 + 0.16 or b2 >= b1 - 0.12:
            continue

        # Ensure the series stays recovered at the end (not rising back up to/above peak,
        # and upper quantile of recovery segment actually drops below peak — prevents recurring high regimes)
        rec_tail = rec_by[len(rec_by) // 2:]
        b_tail = median(rec_tail)
        rec_p85 = percentile(sorted(rec_by), 0.85)
        rec_frac = (b1 - b2) / max(b1 - b0, 1e-6)
        tail_rec_frac = (b1 - b_tail) / max(b1 - b0, 1e-6)
        p85_rec_frac = (b1 - rec_p85) / max(b1 - b0, 1e-6)
        if rec_frac < 0.48 or tail_rec_frac < 0.40 or p85_rec_frac < 0.25:
            continue

        # Check restart transient exclusion on the trimmed elevated core (so padded neighbors can't hide the gap)
        core_thr = b0 + max(0.14, 1.8 * diff_sigma)
        e_start = 0
        while e_start < len(elev_cy) and elev_cy[e_start] < core_thr:
            e_start += 1
        e_end = len(elev_cy) - 1
        while e_end > e_start and elev_cy[e_end] < core_thr:
            e_end -= 1
        if e_start <= e_end:
            core_ct = elev_ct[e_start:e_end + 1]
            core_cy = elev_cy[e_start:e_end + 1]
            core_dur = core_ct[-1] - core_ct[0]
            act_core_lo = bisect.bisect_left(act_t, core_ct[0])
            if act_core_lo > 0 and has_inactive_before(ts, act_mask, act_t[act_core_lo - 1], act_t[act_core_lo]):
                lo_r = bisect.bisect_right(ts, act_t[act_core_lo - 1])
                hi_r = bisect.bisect_left(ts, act_t[act_core_lo])
                has_floor_pts = any(not act_mask[k] for k in range(lo_r, hi_r))
                max_dur = 4.5 if has_floor_pts else 3.5
                if core_dur <= max_dur:
                    peak_idx_e = max(range(len(core_cy)), key=lambda k: core_cy[k])
                    t_peak_rel = core_ct[peak_idx_e] - core_ct[0]
                    pk_elev = max(core_cy[peak_idx_e] - b0, 1e-6)
                    decay_drop = core_cy[peak_idx_e] - core_cy[-1]
                    if t_peak_rel <= max(1.8, 0.45 * core_dur) and (
                        (decay_drop >= max(0.16, 0.28 * pk_elev))
                        or (has_floor_pts and core_dur <= 2.5)
                    ):
                        continue

        # Statistical & recurring-regime validation
        yhat = [b0] * i + [b1] * (j - i) + [b2] * (nb - j)
        res = [y - yh for y, yh in zip(by, yhat)]
        loss = huber_loss(res, delta_h)
        sig_pre = max(mad_sigma(pre_by, b0), diff_sigma, 0.025)
        sig_res = max(mad_sigma(res), diff_sigma, 0.025)
        vif = ar1_vif(bt, res)

        ok_reg, eff_sig, _ = recurring_high_level_check(pre_by, b1, elev_by, sig_pre)
        if not ok_reg:
            continue

        elev = b1 - b0
        drop = b1 - b2
        se_elev = sig_res * math.sqrt(vif * (1.0 / len(pre_by) + 1.0 / len(elev_by)))
        se_drop = sig_res * math.sqrt(vif * (1.0 / len(elev_by) + 1.0 / len(rec_by)))
        if elev < max(0.20, 2.5 * eff_sig) or (elev / max(se_elev, 1e-6)) < 3.4:
            continue
        if drop < max(0.15, 2.0 * eff_sig) or (drop / max(se_drop, 1e-6)) < 2.8:
            continue
        if loss >= 0.90 * loss_null:
            continue

        cand = (loss, i, j, t0, t1, b0, b1, b2, rec_frac, yhat)
        if best_h3 is None or cand[0] < best_h3[0]:
            best_h3 = cand

    # Unconstrained late-onset check: detect when the ONLY real upward jump happens after t_hi (< 14d from end)
    best_late_step = None  # (loss, t_free)
    late_start_idx = bisect.bisect_right(bt, t_hi)
    late_cands = []
    for i in range(max(3, late_start_idx), nb - 1):
        m0, sse0 = seg_sse(0, i)
        m1, sse1 = seg_sse(i, nb)
        if m1 > m0 + 0.12:
            late_cands.append((sse0 + sse1, i))
    late_cands.sort()
    for _, i in late_cands[:6]:
        t_free = 0.5 * (bt[i - 1] + bt[i])
        l_free, b0_fr, b1_fr, _ = fit_ramp_plateau(bt, by, t_free, t_free, delta_h)
        if b1_fr > b0_fr + 0.14:
            if best_late_step is None or l_free < best_late_step[0]:
                best_late_step = (l_free, t_free)

    # ---------- Validate Persistent Models (H1 and H2) ----------
    def validate_persistent(t0, b0, yhat):
        if not check_onset_counts(act_t, t0):
            return False, None
        i_split = bisect.bisect_left(bt, t0)
        if i_split < 3 or (nb - i_split) < 3:
            return False, None
        pre_by = by[:i_split]
        post_by = by[i_split:]
        post_bt = bt[i_split:]
        b_pre = median(pre_by)
        # End level: median of last 40% of post-onset time span (min 3 bins)
        t_cut = post_bt[0] + 0.60 * (post_bt[-1] - post_bt[0])
        end_by = [y for t, y in zip(post_bt, post_by) if t >= t_cut]
        if len(end_by) < 3:
            end_by = post_by[max(0, len(post_by) - 3):]
        end_level = median(end_by)
        post_med = median(post_by)
        delta_end = end_level - b_pre
        delta_med = post_med - b_pre
        eff_delta = max(delta_end, delta_med)
        if delta_end < 0.14 or eff_delta < 0.15:
            return False, None

        res = [y - yh for y, yh in zip(by, yhat)]
        loss = huber_loss(res, delta_h)

        sig_pre = max(mad_sigma(pre_by, b_pre), diff_sigma, 0.02)
        sig_res = max(mad_sigma(res), diff_sigma, 0.02)
        vif = ar1_vif(bt, res)

        # Reject fake confirmed change forced against the t_hi wall when the actual jump occurs after t_hi
        if best_late_step is not None:
            l_late, t_free = best_late_step
            if t_free > t0 + 1.0 and l_late < 0.88 * loss:
                mid_seg = [y for t, y in zip(bt, by) if t0 <= t < t_free]
                if not mid_seg or (median(mid_seg) - b_pre) < max(0.11, 1.8 * sig_pre):
                    return False, None

        ok_reg, eff_sig, is_coshift = recurring_high_level_check(pre_by, end_level, post_by, sig_pre)
        if not ok_reg:
            return False, None

        max_loss_ratio = 0.96 if is_coshift else 0.85
        if loss >= max_loss_ratio * loss_null:
            return False, None

        se_eff = sig_res * math.sqrt(vif * (1.0 / len(pre_by) + 1.0 / len(post_by)))
        if eff_delta / max(eff_sig, 1e-6) < 2.2:
            return False, None
        if eff_delta / max(se_eff, 1e-6) < 3.6:
            return False, None

        return True, (loss, b_pre, end_level, sig_res, vif)

    h1_valid = None
    if best_h1 is not None:
        ok, info = validate_persistent(best_h1[2], best_h1[4], best_h1[6])
        if ok:
            h1_valid = (best_h1, info)

    h2_valid = None
    if best_h2 is not None:
        ok, info = validate_persistent(best_h2[2], best_h2[3], best_h2[4])
        if ok:
            h2_valid = (best_h2, info)

    # ---------- Final Decision Across Confirmed Models ----------
    best_pers_loss = min(
        h1_valid[1][0] if h1_valid else float("inf"),
        h2_valid[1][0] if h2_valid else float("inf"),
    )

    # 1. Spike & recovery wins if valid and beats persistent models on BIC (or no persistent model valid)
    if best_h3 is not None and (
        best_pers_loss == float("inf")
        or (bic_score(best_h3[0], nb, 2.0) < bic_score(best_pers_loss, nb, 0.0) and best_h3[0] < 0.92 * best_pers_loss)
    ):
        loss3, i3, j3, t0_3, t1_3, b0_3, b1_3, b2_3, _, _ = best_h3
        # Refine onset: bound search by spike end t1_3 so short spikes never slide past recovery
        peak_bin = max(range(i3, j3), key=lambda k: by[k])
        t_peak = bt[peak_bin]
        t_step = refine_step_onset(ct, cy, act_t, t0_3, b0_3, b1_3, delta_h, window=8.0, max_t=t1_3)
        # Check if there's a multi-day gradual ramp up to peak
        onset = t_step
        if t_peak - t0_3 >= 3.0:
            sub_bt = bt[:peak_bin + 1]
            sub_by = by[:peak_bin + 1]
            l_step, _, _, _ = fit_ramp_plateau(sub_bt, sub_by, t_step, t_step, delta_h)
            best_ramp = (l_step, t_step)
            for k in valid_bins:
                tk = 0.5 * (bt[k - 1] + bt[k])
                if tk >= t_peak - 1.5:
                    break
                if t_peak - tk <= 25.0:
                    lr, _, _, _ = fit_ramp_plateau(sub_bt, sub_by, tk, t_peak, delta_h)
                    if lr < best_ramp[0] * 0.88:
                        best_ramp = (lr, tk)
            onset = best_ramp[1]
        onset = max(ts[0], min(ts[-1], onset))
        return "spike_recovery", round(onset, 6)

    # 2. Persistent upward change: decide sustained_rise vs step_stable
    if h1_valid is not None or h2_valid is not None:
        if h2_valid is not None and h1_valid is None:
            is_rise = True
        elif h1_valid is not None and h2_valid is None:
            is_rise = False
        else:
            # Both valid: test whether baseline is STILL rising through the end
            h1_obj, h1_info = h1_valid
            h2_obj, h2_info = h2_valid
            t0_ref = h2_obj[2]
            i_post = bisect.bisect_left(bt, t0_ref)
            pt = bt[i_post:]
            py = by[i_post:]
            t_post = pt[-1] - pt[0]

            # Examine the later part of post-onset (last 55% of time span, min 4 bins)
            t_late_start = pt[0] + 0.45 * t_post
            late_pts = [(t, y) for t, y in zip(pt, py) if t >= t_late_start]
            if len(late_pts) < 4:
                late_pts = list(zip(pt[len(pt) // 2:], py[len(py) // 2:]))
            lt = [x[0] for x in late_pts]
            ly = [x[1] for x in late_pts]
            t_late_span = lt[-1] - lt[0]

            sig_res = min(h1_info[3], h2_info[3])
            vif = h2_info[4]
            s_ts = theil_sen_slope(lt, ly)
            s_ols, t_ols = ols_slope_tstat(lt, ly, vif)
            late_gain_ts = s_ts * t_late_span
            late_gain_ols = s_ols * t_late_span
            late_gain = min(late_gain_ts, late_gain_ols) if (late_gain_ts > 0 and late_gain_ols > 0) else 0.5 * (late_gain_ts + late_gain_ols)

            # Also compare middle third vs last third of post-onset
            t_m1 = pt[0] + t_post / 3.0
            t_m2 = pt[0] + 2.0 * t_post / 3.0
            mid_y = [y for t, y in zip(pt, py) if t_m1 <= t < t_m2]
            end_y = [y for t, y in zip(pt, py) if t >= t_m2]
            third_gain = (median(end_y) - median(mid_y)) if (mid_y and end_y) else late_gain

            total_rise = max(h2_info[2] - h2_info[1], h1_info[2] - h1_info[1], 1e-6)

            still_rising = (
                late_gain >= max(0.10, 1.5 * sig_res)
                and late_gain >= 0.14 * total_rise
                and third_gain >= max(0.06, 0.08 * total_rise)
                and t_ols >= 1.8
            )
            # Model fit comparison: H2 vs H1
            loss_h1 = h1_info[0]
            loss_h2 = h2_info[0]
            if still_rising and loss_h2 <= 1.08 * loss_h1:
                is_rise = True
            elif loss_h2 < 0.72 * loss_h1 and late_gain >= max(0.08, 0.10 * total_rise) and t_ols >= 1.5:
                is_rise = True
            else:
                is_rise = False

        if is_rise:
            t0_rise = h2_valid[0][2]
            # Snap to nearest active bracket midpoint if close, and clamp
            idx_c = bisect.bisect_left(ct, t0_rise)
            if 0 < idx_c < len(ct):
                cand_mid = 0.5 * (ct[idx_c - 1] + ct[idx_c])
                if check_onset_counts(act_t, cand_mid) and abs(cand_mid - t0_rise) <= 2.0:
                    t0_rise = cand_mid
            onset = max(ts[0], min(ts[-1], t0_rise))
            return "sustained_rise", round(onset, 6)
        else:
            h1_obj = h1_valid[0]
            t0_s, t1_s, b0_s, b1_s, is_ramp = h1_obj[2], h1_obj[3], h1_obj[4], h1_obj[5], h1_obj[7]
            if (not is_ramp) or (t1_s - t0_s < 2.5):
                onset = refine_step_onset(ct, cy, act_t, t0_s, b0_s, b1_s, delta_h, window=10.0)
            else:
                # Finite ramp: onset is where transition begins
                onset = t0_s
                idx_c = bisect.bisect_left(ct, onset)
                if 0 < idx_c < len(ct):
                    cand_mid = 0.5 * (ct[idx_c - 1] + ct[idx_c])
                    if check_onset_counts(act_t, cand_mid) and abs(cand_mid - onset) <= 2.0:
                        onset = cand_mid
            onset = max(ts[0], min(ts[-1], onset))
            return "step_stable", round(onset, 6)

    # 3. No earlier confirmed change -> check Rule C for insufficient_data
    if check_rule_c(ts, act_mask, act_t, act_y, glitches):
        return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for fname in files:
        in_path = os.path.join(in_dir, fname)
        out_path = os.path.join(out_dir, fname[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        label, onset = classify_series(data["timestamps"], data["values"])
        if onset is not None:
            t0, t1 = data["timestamps"][0], data["timestamps"][-1]
            if onset < t0:
                onset = t0
            elif onset > t1:
                onset = t1
        payload = json.dumps({"label": label, "onset_time": onset}, separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(payload)


if __name__ == "__main__":
    main()
