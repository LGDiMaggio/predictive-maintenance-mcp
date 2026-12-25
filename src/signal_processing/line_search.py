"""
The strongest lines of a spectrum, over the whole of it or its lower part.

No MCP dependency, no file I/O. :func:`find_spectral_lines` takes the peaks
of a spectrum strongest first, leaves out the local maxima that the window
sidelobes of a stronger line account for, and reads each peak it lists as
``line_estimation`` reads it. The peaks above the analyzed range are read
only as far as a peak of the range needs them.

``spectral`` imports :func:`find_spectral_lines`, and callers take it from
there.
"""

import math
from typing import Optional

import numpy as np
from scipy.signal import find_peaks

from .line_estimation import (
    AMPLITUDE_TOLERANCE,
    MAIN_LOBE_BINS,
    PEAK_FLOOR_RATIO,
    SIDELOBE_MARGIN,
    CosineWindow,
    SpectralLine,
    _check_line_arguments,
    _leakage,
    _leakage_of_one,
    _read_line,
    sidelobe_bound,
    window_transform,
)

#: Candidates the line search draws first, per requested line; each later
#: draw is twice the one before. It sets the cost of the search, not its
#: result.
_HEAD_PER_LINE = 16

#: Lines above the analyzed range that the search evaluates for one peak of
#: the range, in the order of what they can put anywhere in the range,
#: before it turns to what they can put in the bin of that peak. Like the
#: next constant it sets the cost of the search, not its result.
_WALK_READS = 32

#: Peaks above the analyzed range kept in that order.
_WALK_BLOCK = 256

#: Sidelobe bounds computed at once when candidates are tested against the
#: lines read: candidates times lines. Like the constants above it sets the
#: cost of the search, not its result.
_LEAKAGE_BLOCK = 4096


def _sidelobe_turn(window: CosineWindow) -> float:
    """Distance from a line, in bins, beyond which its sidelobe bound falls.

    For many samples the bound is ``|a0 - c x^2| / (a0 pi x (x^2 - 1))``,
    ``c = a0 - a1`` (:func:`sidelobe_bound`). With ``c = 0`` (Hann) it falls
    from the main lobe on. With ``c > 0`` (Hamming) it falls to zero at
    ``x^2 = a0 / c``, rises again and falls for good beyond the larger root
    of ``c x^4 - (3 a0 - c) x^2 + a0 = 0``: 4.35 bins for the Hamming
    window. One bin is added for the terms of order ``1 / n``.
    """
    c = window.a0 - window.a1
    if c <= 0.0:
        return float(MAIN_LOBE_BINS)
    b = 3.0 * window.a0 - c
    root = (b + math.sqrt(max(b * b - 4.0 * c * window.a0, 0.0))) / (2.0 * c)
    return max(float(MAIN_LOBE_BINS), math.sqrt(root) + 1.0)


def _crude_sidelobe_bound(
    offset_bins: np.ndarray, n: int, window: CosineWindow
) -> np.ndarray:
    """A bound of :func:`sidelobe_bound` that costs one division.

    With ``rho = n / (n - 1)``, each of the three terms ``1 / s`` of
    :func:`sidelobe_bound` is at most ``n / (2 (x - rho))`` for
    ``rho < x <= n / 2`` (``sin(t) >= 2 t / pi`` up to a quarter turn), so
    the bound is at most
    ``(a0 + a1 (1 + pi / (n - 1))) n / (2 (x - rho) (a0 n - a1))``. It falls
    as ``1 / x`` for any window, about 20 times above the Hamming sidelobes.

    Args:
        offset_bins: Distances from the line in bins, above ``rho`` and up
            to ``n / 2``.
        n: Number of samples of the window, at least 3.
        window: The window.
    """
    rho = n / (n - 1.0)
    scale = (
        (window.a0 + window.a1 * (1.0 + math.pi / (n - 1.0)))
        * n
        / (2.0 * (window.a0 * n - window.a1))
    )
    return scale / (offset_bins - rho)


def _range_is_below_nyquist(num_bins: int, n: int, first_bin: int) -> bool:
    """Whether the spectrum holds bins from 0 Hz to the Nyquist frequency only.

    The distances the two bounds below rest on hold for such a spectrum.
    """
    return first_bin >= 0 and first_bin + num_bins - 0.5 <= n / 2.0


def _bound_into_the_range(
    peaks: np.ndarray,
    peak_values: np.ndarray,
    last_analyzed: int,
    floor: float,
    num_bins: int,
    n: int,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int,
) -> np.ndarray:
    """Upper bound of what each peak above the range can put anywhere in it.

    Taken before the peak is read, as ``2 U E(d)``:

    - ``U``, the peak bin over the reading of a line half a bin away
      (:func:`window_transform` at 0.5): no reading of the peak, on the bin
      or interpolated, is larger;
    - ``d``, the distance from the last analyzed bin to the peak bin, less
      half a bin: the line lies within half a bin of its peak bin, so it
      and its mirror images about 0 Hz and the Nyquist frequency are at
      least ``d`` bins from every bin of the range;
    - ``E(d)``, the largest value of :func:`sidelobe_bound` from ``d``
      outwards; the factor 2 stands for the line and its mirror image.

    Nearer to the range than :func:`_sidelobe_turn` the bound is infinite.
    Beyond it :func:`sidelobe_bound` falls with the distance, so ``E(d)`` is
    its value at ``d`` (a running maximum from the far end guards it against
    rounding). It is computed only where :func:`_crude_sidelobe_bound` gives
    more than *floor*; elsewhere the value returned is that cruder bound.
    For a spectrum that passes the Nyquist frequency every bound is
    infinite.

    Args:
        peaks: Indices of the peaks above the range, ascending.
        peak_values: Their values in the spectrum.
        last_analyzed: Index of the last analyzed bin.
        floor: Value at or below which a bound need not be exact.
        num_bins: Number of bins of the spectrum.
        n: Number of samples of the windowed record.
        window: The window.
        amplitude_scale: Factor from spectrum values to amplitudes.
        first_bin: FFT bin number of the first bin of the spectrum.

    Returns:
        One bound per peak, in the signal's unit.
    """
    bound = np.full(peaks.size, np.inf)
    if not _range_is_below_nyquist(num_bins, n, first_bin):
        return bound
    distance = (peaks - last_analyzed) - 0.5
    reading = peak_values * (2.0 * amplitude_scale / window_transform(0.5, n, window))
    far = np.flatnonzero(distance >= _sidelobe_turn(window))
    bound[far] = reading[far] * _crude_sidelobe_bound(distance[far], n, window)
    close = far[bound[far] > floor]
    if close.size:
        envelope = sidelobe_bound(distance[close], n, window)
        envelope = np.maximum.accumulate(envelope[::-1])[::-1]
        bound[close] = reading[close] * envelope
    return bound


def _bound_at_a_bin(
    peaks: np.ndarray,
    peak_values: np.ndarray,
    index: int,
    floor: float,
    num_bins: int,
    n: int,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int,
) -> np.ndarray:
    """Upper bound of what each peak above the range can put in one bin.

    As :func:`_bound_into_the_range`, with the distances to the bin at
    *index* in place of the distance to the end of the range:
    ``U (E(x) + E(y))``, where ``x`` is the distance from the bin to the
    peak bin and ``y`` the distance from the bin to the nearer mirror image
    of the peak, each less half a bin. It is infinite where either distance
    is below :func:`_sidelobe_turn`, exact where the cruder bound exceeds
    *floor*, and that cruder bound elsewhere. Past the turn the sidelobe
    bound falls by more over half a bin than rounding can move it, so no
    running maximum is needed here.

    Args:
        peaks: Indices of peaks above the range.
        peak_values: Their values in the spectrum.
        index: Index of the bin, inside the analyzed range.
        floor: Value at or below which a bound need not be exact.
        num_bins: Number of bins of the spectrum.
        n: Number of samples of the windowed record.
        window: The window.
        amplitude_scale: Factor from spectrum values to amplitudes.
        first_bin: FFT bin number of the first bin of the spectrum.

    Returns:
        One bound per peak, in the signal's unit.
    """
    bound = np.full(peaks.size, np.inf)
    if not _range_is_below_nyquist(num_bins, n, first_bin):
        return bound
    direct = (peaks - index) - 0.5
    total = peaks + (index + 2.0 * first_bin)
    mirror = np.minimum(total, n - total) - 0.5
    reading = peak_values * (amplitude_scale / window_transform(0.5, n, window))
    turn = _sidelobe_turn(window)
    far = np.flatnonzero((direct >= turn) & (mirror >= turn))
    bound[far] = reading[far] * (
        _crude_sidelobe_bound(direct[far], n, window)
        + _crude_sidelobe_bound(mirror[far], n, window)
    )
    close = far[bound[far] > floor]
    if close.size:
        bound[close] = reading[close] * (
            sidelobe_bound(direct[close], n, window)
            + sidelobe_bound(mirror[close], n, window)
        )
    return bound


class _LinesAboveTheRange:
    """The peaks above the analyzed range, read only as far as they matter.

    A peak of the range needs, of the lines above the range that are
    stronger than it, three things: whether one of them is within its main
    lobe, whether twice the bound of one of them reaches it, and the largest
    bound of one of them when that exceeds ``AMPLITUDE_TOLERANCE`` of the
    peak. All three follow from the lines near the range and from the one
    line that can put most into the bin of the peak. Finding that line does
    not take reading every line: a bound taken before reading says how much
    a line can put there at most, the lines are read in descending order of
    that bound, and the reading stops at the first line whose bound is not
    above the largest amount found so far, or not above
    ``AMPLITUDE_TOLERANCE`` of the peak. No line left unread can then put
    more into the bin than the largest found, nor enough for a note, nor
    half the peak; and a line within :func:`_sidelobe_turn` of the range
    has an infinite bound and is always read. The lines listed are
    therefore, in every field, those of a search that reads every stronger
    peak above the range.

    The order is first that of :func:`_bound_into_the_range`, the same for
    every peak of the range. It is loose for a peak far from the end of the
    range, so after ``_WALK_READS`` lines, or at the end of the
    ``_WALK_BLOCK`` peaks kept in that order, the search turns once to
    :func:`_bound_at_a_bin` for the peaks not yet evaluated. That bound is
    also never below what the line puts in the bin, so the same stopping
    rule leaves the result unchanged.

    A line is read from its own bins, whatever stands beside it, and once:
    a reading does not depend on the peak of the range it is read for.
    """

    def __init__(
        self,
        values: np.ndarray,
        peaks: np.ndarray,
        peak_values: np.ndarray,
        last_analyzed: int,
        smallest_inside: float,
        n: int,
        bin_hz: float,
        window: CosineWindow,
        amplitude_scale: float,
        first_bin: int,
    ) -> None:
        self._values = values
        self._geometry = (values.size, n, window, amplitude_scale, first_bin)
        self._bin_hz = bin_hz
        # A peak that can put no more than this anywhere in the range is
        # below the note threshold of every peak of the range.
        floor = AMPLITUDE_TOLERANCE * smallest_inside
        bound = _bound_into_the_range(
            peaks, peak_values, last_analyzed, floor, *self._geometry
        )
        needed = bound > floor
        self._peaks = peaks[needed]
        self._peak_values = peak_values[needed]
        self._bound = bound[needed]
        size = self._bound.size
        self._block_is_all = size <= _WALK_BLOCK
        top = np.arange(size)
        if not self._block_is_all:
            top = np.argpartition(self._bound, size - _WALK_BLOCK)[size - _WALK_BLOCK :]
        self._block = top[np.argsort(-self._bound[top], kind="stable")]
        self._read: dict[int, SpectralLine] = {}

    def for_peak(
        self, index: int, value: float
    ) -> tuple[list[SpectralLine], float, list[SpectralLine]]:
        """The lines above the range that matter to the peak at *index*.

        Args:
            index: Index of a peak of the analyzed range.
            value: Its value in the spectrum.

        Returns:
            The lines evaluated for the peak, the largest amount one of
            them can put in its bin (0 without one), and those of them read
            for the first time in this call.
        """
        num_bins, n, window, amplitude_scale, first_bin = self._geometry
        bin_number = float(first_bin + index)
        note = AMPLITUDE_TOLERANCE * value * amplitude_scale
        evaluated: list[SpectralLine] = []
        new: list[SpectralLine] = []
        visited: list[int] = []
        largest = 0.0

        def evaluate(k: int) -> float:
            line = self._read.get(k)
            if line is None:
                line = _read_line(
                    self._values,
                    int(self._peaks[k]),
                    n,
                    self._bin_hz,
                    window,
                    amplitude_scale,
                    first_bin,
                    [],
                )
                self._read[k] = line
                new.append(line)
            evaluated.append(line)
            visited.append(k)
            return _leakage_of_one(
                bin_number,
                line.position_bins,
                line.amplitude,
                n,
                window,
            )

        finished = self._block_is_all
        for k in self._block.tolist():
            if self._bound[k] <= max(largest, note):
                finished = True
                break
            if self._peak_values[k] <= value:
                continue
            if len(visited) >= _WALK_READS:
                finished = False
                break
            largest = max(largest, evaluate(k))
        if not finished:
            floor = max(largest, note)
            unvisited = (self._bound > floor) & (self._peak_values > value)
            unvisited[visited] = False
            rest = np.flatnonzero(unvisited)
            at_the_bin = _bound_at_a_bin(
                self._peaks[rest],
                self._peak_values[rest],
                index,
                floor,
                *self._geometry,
            )
            above = at_the_bin > floor
            rest, at_the_bin = rest[above], at_the_bin[above]
            for j in np.argsort(-at_the_bin, kind="stable").tolist():
                if at_the_bin[j] <= max(largest, note):
                    break
                largest = max(largest, evaluate(int(rest[j])))
        return evaluated, largest, new


def find_spectral_lines(
    values: np.ndarray,
    num_lines: int,
    n: int,
    bin_hz: float,
    window: CosineWindow,
    amplitude_scale: float,
    first_bin: int = 1,
    analyzed_bins: Optional[int] = None,
) -> list[SpectralLine]:
    """The strongest lines of a spectrum, each read once.

    A peak is a bin above both its neighbours, and both must lie inside the
    analyzed range: its first and its last bin are never peaks. The skirt
    of a constant offset next to 0 Hz and the skirt of a line just above
    the end of the range rise towards a bin outside the range and are not
    peaks. A run of equal bins above both its sides is one peak, at its
    middle. A local maximum below ``PEAK_FLOOR_RATIO`` times the strongest
    is numerical residue and is not a peak.

    The largest bins of a spectrum are not its peaks: the window spreads
    one line over adjacent bins, and its sidelobes are local maxima too.
    Peaks are taken strongest first, and a local maximum is attributed to a
    stronger line, and not listed, when it is outside the main lobe of that
    line and reads below ``SIDELOBE_MARGIN`` times the bound of its
    sidelobes there (:func:`sidelobe_bound`, for the line and for its
    mirror image). A local maximum inside the main lobe of a stronger line
    is listed, as ``"unresolved"``: one stationary line has no second
    maximum there.

    When the analyzed range is the lower part of the spectrum
    (*analyzed_bins*), the peaks above it are not listed and do not count
    towards *num_lines*. A peak of the range is tested against every
    stronger peak above the range as against a stronger line of the range:
    it is attributed to it, unresolved with it, or carries its leakage.
    Each peak above the range stands for a line read from its own bins,
    whatever other line stands beside it. Of these lines the search reads
    those near the range and, for each peak of the range, the ones that can
    put most into its bin, until no line left unread can put more there
    than the largest amount found, or enough for a note. The lines listed
    are those of a search that reads every one.

    Each listed peak is read as :func:`estimate_lines` reads it, and the
    same conditions apply. Only the peaks taken are interpolated. The cost
    grows with the square of the lines listed: it suits a list of tens of
    lines, not of thousands.

    Args:
        values: Spectrum on a uniform frequency axis, on any linear scale.
        num_lines: Largest number of lines to return, at least 1.
        n: Number of samples of the windowed record.
        bin_hz: Bin spacing, ``fs / n`` (Hz).
        window: The window the spectrum was computed with.
        amplitude_scale: Factor from *values* to amplitudes corrected for
            the window gain.
        first_bin: FFT bin number of ``values[0]``.
        analyzed_bins: Number of leading bins of *values* that make the
            analyzed range; ``None`` for all of them.

    Returns:
        Up to *num_lines* lines of the analyzed range, sorted by frequency.
        Fewer when it has fewer peaks; none for a spectrum without an
        interior maximum (zeros, a constant, a monotonic skirt).

    Raises:
        ValueError: If *values* is not 1-D, *n* is below 3, *bin_hz* is not
            positive, *num_lines* is below 1 or *analyzed_bins* is not
            between 0 and the number of bins.
    """
    values = _check_line_arguments(values, n, bin_hz)
    if num_lines < 1:
        raise ValueError(f"num_lines must be at least 1, got {num_lines!r}.")
    stop = values.size if analyzed_bins is None else int(analyzed_bins)
    if not 0 <= stop <= values.size:
        raise ValueError(
            f"analyzed_bins must lie between 0 and the {values.size} bins of the "
            f"spectrum, got {analyzed_bins!r}."
        )
    analyzed = values[:stop]

    pool = find_peaks(values)[0]
    pool_values = values[pool]
    if pool.size:
        floor = PEAK_FLOOR_RATIO * float(np.max(pool_values))
        kept = (pool_values > 0.0) & (pool_values >= floor)
        pool, pool_values = pool[kept], pool_values[kept]

    # A peak of the analyzed range has both neighbours inside it: its index
    # is below the last analyzed bin. The pool is in ascending order, so the
    # peaks of the range come first; the others are read only as far as a
    # peak of the range needs them.
    split = int(np.searchsorted(pool, stop - 1))
    if split == 0:
        return []
    above = None
    if split < pool.size:
        above = _LinesAboveTheRange(
            values,
            pool[split:],
            pool_values[split:],
            stop - 1,
            float(np.min(pool_values[:split])) * amplitude_scale,
            n,
            bin_hz,
            window,
            amplitude_scale,
            first_bin,
        )
        pool, pool_values = pool[:split], pool_values[:split]

    def strength(line: SpectralLine) -> tuple[float, int]:
        return -float(values[line.bin_index]), line.bin_index

    def unexplained(candidates: np.ndarray, sources: list[SpectralLine]) -> np.ndarray:
        """The candidates the sidelobes of no line of *sources* account for."""
        if not candidates.size or not sources:
            return candidates
        positions = np.array([line.position_bins for line in sources])
        strengths = np.array([line.amplitude for line in sources])

        def beyond(left: np.ndarray, at: np.ndarray, of: np.ndarray) -> np.ndarray:
            """Those of *left* that the lines of amplitudes *of* at *at* do
            not account for: one line for each candidate, or a column of
            lines for all of them."""
            bound = _leakage(left + float(first_bin), at, of, n, window)
            if bound.ndim == 2:
                bound = bound.max(axis=0)
            kept: np.ndarray = left[
                values[left] * amplitude_scale >= SIDELOBE_MARGIN * bound
            ]
            return kept

        # A candidate one line accounts for is not tested against another,
        # so the order of the tests sets the cost and not the result. Most
        # candidates lie within the sidelobes of a line next to them: each
        # is tested first against the nearest line above it and the nearest
        # below it, the one with the larger amplitude over distance first.
        if len(sources) > 2:
            order = np.argsort(positions, kind="stable")
            ordered = positions[order]
            for turn in (0, 1):
                if not candidates.size:
                    break
                bins = candidates + float(first_bin)
                upper = np.searchsorted(ordered, bins)
                above = order[np.minimum(upper, len(sources) - 1)]
                below = order[np.maximum(upper - 1, 0)]
                above_first = strengths[above] / np.maximum(
                    np.abs(positions[above] - bins), 0.5
                ) >= strengths[below] / np.maximum(np.abs(bins - positions[below]), 0.5)
                chosen = np.where(above_first == (turn == 0), above, below)
                candidates = beyond(candidates, positions[chosen], strengths[chosen])
        # Then against every line, a block of lines at a time (one line for
        # a long list of candidates). Each block is given only the
        # candidates the blocks before it left.
        first = 0
        while first < len(sources) and candidates.size:
            step = max(1, _LEAKAGE_BLOCK // candidates.size)
            candidates = beyond(
                candidates,
                positions[first : first + step, np.newaxis],
                strengths[first : first + step, np.newaxis],
            )
            first += step
        return candidates

    # The strongest candidates are read first, a head at a time. A head is
    # tested against the lines read so far when it is drawn from the pool,
    # and against each line read from it; the candidates left in the pool
    # are tested only if they are drawn. A candidate is thus read only if no
    # line read before it accounts for it, strongest first and among equals
    # the lower bin, with the result of testing every candidate in turn.
    # This keeps a long record with a noise floor to the candidates drawn.
    # Each head is twice the one before, so that a pool one strong line
    # accounts for is drawn in a few steps. Every line read is stronger than
    # the candidates still in the head and in the pool, a line above the
    # range included: it is read for a candidate it is stronger than.
    head_size = _HEAD_PER_LINE * num_lines
    sources: list[SpectralLine] = []  # every line read, above the range too
    listed: list[SpectralLine] = []  # those inside the analyzed range
    while pool.size and len(listed) < num_lines:
        if pool.size > head_size:
            cut = np.partition(pool_values, pool.size - head_size)[
                pool.size - head_size
            ]
            below = pool_values < cut
            head = pool[pool_values >= cut]
            pool, pool_values = pool[below], pool_values[below]
        else:
            head, pool, pool_values = pool, pool[:0], pool_values[:0]
        head = unexplained(head, sources)
        while head.size and len(listed) < num_lines:
            index = int(head[np.argmax(values[head])])
            head = head[head != index]
            stronger = listed
            if above is not None:
                evaluated, largest, new = above.for_peak(index, float(values[index]))
                if new:
                    sources.extend(new)
                    head = unexplained(head, new)
                if float(values[index]) * amplitude_scale < SIDELOBE_MARGIN * largest:
                    # Within the sidelobes of a line above the range.
                    continue
                stronger = sorted(listed + evaluated, key=strength)
            # Read from the analyzed bins alone.
            line = _read_line(
                analyzed, index, n, bin_hz, window, amplitude_scale, first_bin, stronger
            )
            sources.append(line)
            listed.append(line)
            head = unexplained(head, [line])
        head_size *= 2
    return sorted(listed, key=lambda line: line.bin_index)
