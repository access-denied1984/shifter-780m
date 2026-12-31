"""Process-wide HTTP counters. Scraping never acquires the generation lock."""

import threading


class Metrics:
    # Only export numeric fields from the response timings, never request labels.
    TOTALS = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
              "draft_n", "draft_n_accepted", "draft_rounds")
    RATES = ("prompt_per_second", "predicted_per_second")

    def __init__(self):
        self._lock = threading.Lock()
        self._totals = dict.fromkeys(("requests", "errors", "disconnects", *self.TOTALS), 0)
        self._gauges = dict.fromkeys(("in_flight", *self.RATES), 0)

    def begin(self):
        with self._lock:
            self._totals["requests"] += 1
            self._gauges["in_flight"] += 1

    def end(self, failure):
        with self._lock:
            self._gauges["in_flight"] -= 1
            if failure:
                self._totals[failure] += 1

    def in_flight(self):
        with self._lock:
            return self._gauges["in_flight"]

    def record(self, timings):
        with self._lock:
            for field in self.TOTALS:
                self._totals[field] += timings.get(field, 0)
            for field in self.RATES:
                self._gauges[field] = timings[field]

    def exposition(self):
        with self._lock:
            totals, gauges = self._totals.copy(), self._gauges.copy()
        lines = []
        for fields, suffix, kind in ((totals, "_total", "counter"), (gauges, "", "gauge")):
            for field, value in fields.items():
                name = f"shifter_{field}{suffix}"
                lines.append(f"# TYPE {name} {kind}\n{name} {value}\n")
        return "".join(lines).encode()
