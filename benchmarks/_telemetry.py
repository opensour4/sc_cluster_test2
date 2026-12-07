"""SMI sampling with monotonic timestamps shared by benchmark processes."""
import csv
import math
import re
import statistics
import subprocess
import threading
import time

from ._common import smi_executable


INTERVAL_S = 0.150
FIELDS = ("sm_clock_mhz", "power_w", "temperature_c")
ALIASES = (
    ("gpu", "ppu", "idx", "index", "card", "device"),
    ("pclk", "sclk", "smclk", "smclock", "sm_clock", "gclk", "grclk", "graphics", "sm_mhz", "sm_clock_mhz"),
    ("pwr", "power", "power_w", "powerdraw", "power_usage"),
    ("ptemp", "gtemp", "temp", "temperature", "temp_c", "temperature_c", "gpu_temp"),
)


def _number(cell):
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:MHz|W|°?C)?", cell.strip(), re.I)
    return float(match[1]) if match else None


def parse_nvidia_smi(output):
    cards = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row or not row[0].strip().isdigit():
            continue
        if len(row) != 4 or int(row[0]) in cards:
            raise ValueError(f"Unexpected GPU telemetry row {row}")
        cards[int(row[0])] = dict(zip(FIELDS, map(_number, row[1:])))
    return cards


def parse_ppu_dmon(output):
    cards, columns = {}, None
    for line in output.splitlines():
        tokens = line.strip().lstrip("#").replace("|", " ").split()
        if not tokens:
            continue
        header = [re.split(r"[\[(]", token.lower())[0].strip(":") for token in tokens]
        if all(any(v in names for v in header) for names in ALIASES):
            columns = [next(i for i, v in enumerate(header) if v in names) for names in ALIASES]
        elif columns and len(tokens) > max(columns) and tokens[columns[0]].isdigit():
            values = [_number(tokens[i]) for i in columns[1:]]
            cards[int(tokens[columns[0]])] = dict(zip(FIELDS, values))
    return cards


def _read(argv, parser):
    result = subprocess.run(argv, text=True, capture_output=True, check=True, timeout=10)
    return parser(result.stdout)


def _complete(rows, cards):
    return all(i in rows and all(rows[i].get(k) is not None and math.isfinite(rows[i][k])
                                 for k in FIELDS) for i in cards)


class Sampler:
    def __init__(self, cards, ppu):
        self.cards = list(cards)
        exe = smi_executable(ppu)
        if not exe:
            raise RuntimeError(f"Missing {'ppu-smi' if ppu else 'nvidia-smi'} telemetry executable")
        candidates = []
        if ppu:
            candidates.append(([exe, "dmon", "-s", "pc", "-c", "1"], parse_ppu_dmon))
        for clock in ("clocks.sm", "clocks.current.sm", "clocks.current.graphics"):
            for temp in (("temperature.gpu", "temperature.ppu") if ppu else ("temperature.gpu",)):
                fields = f"index,{clock},power.draw,{temp}"
                candidates.append(([exe, "--query-gpu=" + fields, "--format=csv,noheader,nounits"], parse_nvidia_smi))
        failures, usable = [], []
        for argv, parser in candidates:
            start = time.monotonic()
            try:
                if not _complete(_read(argv, parser), self.cards):
                    raise ValueError("Missing SM clock, power or temperature on a selected card")
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                failures.append(str(exc))
                continue
            elapsed = time.monotonic() - start
            usable.append((elapsed, argv, parser))
            if elapsed <= INTERVAL_S:
                break
        if not usable:
            raise RuntimeError("No usable SMI telemetry query: " + ", ".join(failures))
        self.probe_s, self.argv, self.parser = min(usable, key=lambda option: option[0])
        self.samples = []
        self.errors = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, name="smi-sampler", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def _sample(self):
        while not self.stop.is_set():
            start = time.monotonic_ns()
            try:
                rows = _read(self.argv, self.parser)
                end = time.monotonic_ns()
                if not _complete(rows, self.cards):
                    raise ValueError("Incomplete SMI sample")
                self.samples.append((start, end, {i: rows[i] for i in self.cards}))
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                self.errors.append(str(exc))
            self.stop.wait(max(0., INTERVAL_S - (time.monotonic_ns() - start) / 1e9))

    def metadata(self):
        starts = [a for a, _, _ in self.samples]
        return dict(command=self.argv, target_interval_ms=1000 * INTERVAL_S,
                    observed_mean_interval_ms=(starts[-1]-starts[0]) / (len(starts)-1) / 1e6
                    if len(starts) > 1 else None, sample_count=len(starts), errors=self.errors)


def window_stats(samples, windows, cards):
    selected = [rows for start, end, rows in samples if any(a <= start <= end <= b for a, b in windows)]
    per_card = {}
    for card in cards:
        card_stats = {}
        for key in FIELDS:
            values = [row[card][key] for row in selected]
            card_stats[key] = (dict(mean=statistics.fmean(values), min=min(values), max=max(values))
                               if values else None)
        per_card[str(card)] = card_stats
    return dict(samples=len(selected), per_card=per_card)
