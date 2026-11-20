import requests, time, os, csv, sys, json, threading, heapq
from collections import deque
import pandas as pd

API_URL = (
    "https://photovoltaic-geographic-information-system."
    "ec.europa.eu/api/v6/performance/broadband"
)

GOVERNORATES = {
    "Damascus": (33.5138, 36.2765), "Rural Damascus": (33.5717, 36.4027),
    "Aleppo": (36.2021, 37.1343), "Homs": (34.7324, 36.7137),
    "Hama": (35.1318, 36.7578), "Latakia": (35.5317, 35.7900),
    "Tartus": (34.8890, 35.8866), "Idlib": (35.9306, 36.6339),
    "Raqqa": (35.9528, 39.0079), "Deir ez-Zor": (35.3359, 40.1408),
    "Hasakah": (36.5024, 40.7477), "Daraa": (32.6189, 36.1021),
    "As-Suwayda": (32.7089, 36.5695), "Quneitra": (33.1250, 35.8240),
}

# ======================= SETTINGS =======================
START_DATE, END_DATE = "2014-01-01", "2023-12-31"
SOURCES = ["SARAH-3"]
ANALYSIS = "Simple"
WORKERS = 4                # threads; see the note on speed below
LIMIT_PER_HOUR = 190       # keep at 190 until you KNOW the API allows more
MAX_ATTEMPTS = 6           # tries per day before giving up until the next run
MAX_CONSECUTIVE_FAILS = 30 # stop everything if this many requests fail in a row
DATA_DIR = "/var/data"

os.makedirs(DATA_DIR, exist_ok=True)

OUT = os.path.join(DATA_DIR, "daily_energy.csv")
LOG = os.path.join(DATA_DIR, "request_log.txt")
FAILED_OUT = os.path.join(DATA_DIR, "failed_tasks.csv")
# ========================================================

BASE = {
    "installation_height": 3, "surface_orientation": 180, "surface_tilt": 45,
    "timezone": "UTC", "linke_turbidity_factor_series": 2, "albedo": 0.2,
    "horizon_profile": "PVGIS", "shading_model": "PVGIS",
    "photovoltaic_module": "cSi:Free standing 2025", "photovoltaic_module_type": "Mono-Facial",
    "bifacialy_factor": 0.7, "module_height": 1, "module_length": 2,
    "system_efficiency": 0.86, "power_model": "Huld 2011", "peak-power": 1,
    "angle_output_units": "Radians", "analysis": ANALYSIS,
}
RESPONSE_COLS = [
    "photovoltaic_performance.latitude", "photovoltaic_performance.longitude",
    "photovoltaic_performance.elevation", "photovoltaic_performance.start_time",
    "photovoltaic_performance.end_time", "photovoltaic_performance.total_in_plane_irradiance",
    "photovoltaic_performance.energy", "photovoltaic_performance.reflectivity_effect_percentage",
    "statistics.yearly_average_global_inclined_irradiance_before_reflectivity.value",
    "statistics.average_temperature.value", "statistics.start", "statistics.end",
    "statistics.count", "statistics.minimum.value", "statistics.mean.value",
    "statistics.maximum.value", "statistics.sum.value", "statistics.variance.value",
    "statistics.standard_deviation.value", "statistics.time_of_minimum",
    "statistics.index_of_minimum", "statistics.time_of_maximum", "statistics.index_of_maximum",
    "statistics.monthly_energy_summary.value",
    "statistics.monthly_global_inclined_irradiance_before_reflectivity_summary.value",
    "statistics.average_temperature_per_month.value",
]
FIELDS = (["governorate", "lat", "lon", "period_start", "period_end",
           "irradiance_source", "photovoltaic_module_type"] + RESPONSE_COLS)
ENERGY = "photovoltaic_performance.energy"

stop = threading.Event()
print_lock = threading.Lock()


class Stopped(Exception):
    pass


def say(msg):
    with print_lock:
        print(msg, flush=True)


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


# ---------- thread-safe rate limiter that remembers across restarts ----------
class RateLimiter:
    def __init__(self, limit):
        self.lock = threading.Lock()
        self.limit = limit
        self.pause_until = self.next_slot = self.last_cut = 0.0
        self.sent = deque()
        now = time.time()
        if os.path.exists(LOG):
            stamps = []
            with open(LOG) as f:
                for line in f:
                    try:
                        t = float(line)
                        if now - t < 3600:
                            stamps.append(t)
                    except ValueError:
                        pass
            self.sent = deque(sorted(stamps))
        self.log = open(LOG, "a")

    def acquire(self):
        while True:
            if stop.is_set():
                raise Stopped()
            with self.lock:
                now = time.time()
                while self.sent and now - self.sent[0] >= 3600:
                    self.sent.popleft()
                if now < self.pause_until:
                    wait = self.pause_until - now
                elif len(self.sent) >= self.limit:
                    wait = 3600 - (now - self.sent[0]) + 1
                elif now < self.next_slot:
                    wait = self.next_slot - now
                else:
                    self.next_slot = now + 3600.0 / self.limit      # even spacing, no bursts
                    self.sent.append(now)
                    self.log.write(f"{now}\n")
                    self.log.flush()
                    os.fsync(self.log.fileno())                     # counted on disk BEFORE sending
                    return
            time.sleep(min(wait, 1.0))

    def slow_down(self, retry_after):
        with self.lock:
            now = time.time()
            wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 600.0
            self.pause_until = max(self.pause_until, now + wait)
            if now - self.last_cut > 60:                            # one cut per burst of 429s
                self.last_cut = now
                self.limit = max(10, int(self.limit * 0.75))
                say(f"\n  HTTP 429: all threads pause {fmt(wait)}; limit lowered to "
                    f"{self.limit}/hour\n")


limiter = RateLimiter(LIMIT_PER_HOUR)


def get_path(d, path):
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    if isinstance(cur, dict) and "value" in cur:
        cur = cur["value"]
    if isinstance(cur, (list, dict)):
        cur = json.dumps(cur)
    return cur


def fetch_once(task):
    """One attempt. Returns (row, kind, info); kind is 'retry' or 'fatal' when row is None."""
    gov, lat, lon, src, day, attempt = task
    start, end = day.strftime("%Y-%m-%dT00:00:00"), day.strftime("%Y-%m-%dT23:59:59")
    params = {**BASE, "latitude": lat, "longitude": lon, "irradiance_source": src,
              "start_time": start, "end_time": end}
    limiter.acquire()
    try:
        r = requests.get(API_URL, params=params, timeout=60)
        
    except requests.RequestException as e:
        return None, "retry", type(e).__name__
    if r.status_code == 429:
        limiter.slow_down(r.headers.get("Retry-After", ""))
        return None, "retry", "HTTP 429"
    if r.status_code >= 500:
        return None, "retry", f"HTTP {r.status_code}"
    if not r.ok:
        return None, "fatal", f"HTTP {r.status_code}: {r.text[:150]}"
    try:
        resp = r.json()
        if get_path(resp, ENERGY) is None:
            return None, "fatal", "no energy in response"
        row = {"governorate": gov, "lat": lat, "lon": lon,
               "period_start": start, "period_end": end,
               "irradiance_source": src,
               "photovoltaic_module_type": BASE["photovoltaic_module_type"]}
        for col in RESPONSE_COLS:
            row[col] = get_path(resp, col)
        return row, None, None
    except Exception as e:
        return None, "fatal", f"bad response: {e}"


# ---------- schema check, then what is left to do ----------
if os.path.exists(OUT) and os.path.getsize(OUT) > 0:
    with open(OUT, encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    if header != FIELDS:
        sys.exit(f"{OUT} has a different column layout than this script.\n"
                 "Rename it (for example daily_energy_old.csv) and run again.")

days = pd.date_range(START_DATE, END_DATE, freq="D")
done = set()
if os.path.exists(OUT) and os.path.getsize(OUT) > 0:
    old = pd.read_csv(OUT, usecols=["governorate", "irradiance_source", "period_start"], dtype=str)
    done = set(zip(old["governorate"], old["irradiance_source"], old["period_start"].str[:10]))
    print(f"Found {len(old)} saved rows in {OUT}")

tasks = [(g, lat, lon, src, d, 0)
         for g, (lat, lon) in GOVERNORATES.items() for src in SOURCES for d in days
         if (g, src, d.strftime("%Y-%m-%d")) not in done]
tasks.sort(key=lambda t: (t[4].year, t[0], t[4]))             # complete years first
total = len(tasks)
print(f"{total} requests left | {WORKERS} workers | limit {LIMIT_PER_HOUR}/hour | "
      f"about {total / LIMIT_PER_HOUR:.0f} hours at that limit")
print(f"Requests already sent in the last hour: {len(limiter.sent)}\n")
if total == 0:
    sys.exit("Nothing left to do.")

# ---------- shared state ----------
WAIT = object()
sched_lock = threading.Lock()
write_lock = threading.Lock()
main_tasks = deque(tasks)
retry_heap = []                        # (not_before_time, seq, task)
in_flight = 0
seq = 0
stats = {"ok": 0, "failed": 0, "retries": 0, "consecutive": 0}
t0 = time.time()

new_file = not os.path.exists(OUT) or os.path.getsize(OUT) == 0
out_f = open(OUT, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(out_f, fieldnames=FIELDS)
if new_file:
    writer.writeheader()
fail_new = not os.path.exists(FAILED_OUT)
fail_f = open(FAILED_OUT, "a", newline="", encoding="utf-8")
fail_w = csv.writer(fail_f)
if fail_new:
    fail_w.writerow(["governorate", "date", "irradiance_source", "reason"])


def take():
    global in_flight
    with sched_lock:
        if retry_heap and retry_heap[0][0] <= time.time():      # due retries go first
            in_flight += 1
            return heapq.heappop(retry_heap)[2]
        if main_tasks:
            in_flight += 1
            return main_tasks.popleft()
        if retry_heap or in_flight > 0:
            return WAIT                                          # others may still add retries
        return None


def handle(task):
    global seq
    gov, lat, lon, src, day, attempt = task
    row, kind, info = fetch_once(task)

    if row:
        with write_lock:
            writer.writerow(row)
            out_f.flush()
            os.fsync(out_f.fileno())                             # row is safe on disk
        with sched_lock:
            stats["ok"] += 1
            stats["consecutive"] = 0
            ok, pending = stats["ok"], len(retry_heap)
            remaining = total - stats["ok"] - stats["failed"]
        eta = (time.time() - t0) / ok * remaining
        say(f"[{ok}/{total}] OK     {gov:<15} {day:%Y-%m-%d} "
            f"energy={float(row[ENERGY]):.3f} kWh | retry queue: {pending} "
            f"| rate cap {limiter.limit}/h | ETA {fmt(eta)}")
        return

    with sched_lock:
        stats["consecutive"] += 1
        too_many = stats["consecutive"] >= MAX_CONSECUTIVE_FAILS

    if kind == "retry" and attempt + 1 < MAX_ATTEMPTS:
        delay = 5 if info == "HTTP 429" else min(900, 30 * 2 ** attempt)
        with sched_lock:
            seq += 1
            heapq.heappush(retry_heap, (time.time() + delay, seq,
                                        (gov, lat, lon, src, day, attempt + 1)))
            stats["retries"] += 1
        say(f"          RETRY  {gov:<15} {day:%Y-%m-%d} {info} -> attempt {attempt + 2}/"
            f"{MAX_ATTEMPTS} in {fmt(delay)} (main flow continues)")
    else:
        with sched_lock:
            stats["failed"] += 1
        with write_lock:
            fail_w.writerow([gov, day.strftime("%Y-%m-%d"), src, info])
            fail_f.flush()
        say(f"          FAILED {gov:<15} {day:%Y-%m-%d} {info} (will be retried on the next run)")

    if too_many:
        say(f"\n{MAX_CONSECUTIVE_FAILS} failures in a row. Stopping to protect your quota.")
        stop.set()


def worker():
    global in_flight
    while not stop.is_set():
        task = take()
        if task is None:
            return
        if task is WAIT:
            time.sleep(1)
            continue
        try:
            handle(task)
        except Stopped:
            return
        finally:
            with sched_lock:
                in_flight -= 1


threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
for t in threads:
    t.start()
try:
    while any(t.is_alive() for t in threads):
        time.sleep(1)
except KeyboardInterrupt:
    say("\nStopping... finishing the requests already in flight.")
    stop.set()
    for t in threads:
        t.join(timeout=70)

out_f.close()
fail_f.close()
print(f"\nThis run: {stats['ok']} saved, {stats['failed']} failed, "
      f"{stats['retries']} retries, in {fmt(time.time() - t0)}")
if stats["failed"] or main_tasks:
    print("Run the script again to continue and to retry the failed days.")
