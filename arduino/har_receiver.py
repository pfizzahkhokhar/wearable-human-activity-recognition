"""receive and record readings from the thigh and shin sensors"""
import asyncio
import csv
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from bleak import BleakClient, BleakScanner

if __package__:
    from .imu_protocol import CHAR_UUID, CSV_HEADER, NODE_NAMES, parse_packet
else:
    from imu_protocol import CHAR_UUID, CSV_HEADER, NODE_NAMES, parse_packet

OUT_DIR = Path(__file__).resolve().parent / "data"
RUN_TAG = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
BLE_SETUP_LOCK = asyncio.Lock()


# track connection state and received packet counts
class NodeStats:
    def __init__(self):
        self.received = 0
        self.invalid = 0
        self.window_count = 0
        self.state = "waiting"

    def update(self):
        self.received += 1
        self.window_count += 1
        self.state = "streaming"


@asynccontextmanager
async def connected_node(name, stats):
    """serialize bluetooth setup while allowing both sensors to stream together"""
    stats.state = "waiting for adapter"
    try:
        async with AsyncExitStack() as stack:
            async with BLE_SETUP_LOCK:
                stats.state = "scanning"
                print(f"[{name}] Scanning...")
                device = await BleakScanner.find_device_by_name(name, timeout=15.0)
                if device is None:
                    raise RuntimeError(
                        f"{name} was not found. Check power, advertised name, "
                        "and disconnect nRF Connect or other collectors."
                    )
                stats.state = "connecting"
                print(f"[{name}] Found {device.address}; connecting...")
                client = await stack.enter_async_context(BleakClient(device))
                print(f"[{name}] Connected")
                stats.state = "subscribing"

            yield client
    finally:
        stats.state = "disconnected"


# record notifications and reconnect after connection failures
async def run_node(name: str, stats: NodeStats):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{RUN_TAG}_{name}.csv"
    with open(path, "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        f.flush()

        while True:
            try:
                async with connected_node(name, stats) as client:

                    def on_data(_, data: bytearray):
                        now = time.time()
                        try:
                            node_us, row = parse_packet(data)
                        except ValueError as error:
                            stats.invalid += 1
                            print(f"[{name}] Sample skipped: {error}")
                            return
                        stats.update()
                        writer.writerow([f"{now:.6f}", node_us, *row])

                    stats.state = "waiting for data"
                    await client.start_notify(CHAR_UUID, on_data)
                    print(f"[{name}] Notifications enabled")
                    while client.is_connected:
                        await asyncio.sleep(0.5)
                        f.flush()
                print(f"[{name}] disconnected, retrying")
            except Exception as e:
                stats.state = "retrying"
                print(f"[{name}] error: {e!r}, retrying in 2 s")
                await asyncio.sleep(2)


# report the current sample rate and connection state
async def report(all_stats):
    last_report = time.monotonic()
    while True:
        await asyncio.sleep(1)
        now = time.monotonic()
        elapsed = now - last_report
        last_report = now
        parts = []
        for name, s in all_stats.items():
            parts.append(
                f"{name}: {s.window_count / elapsed:5.1f}/s"
                f"  received={s.received}  invalid={s.invalid}  state={s.state}"
            )
            s.window_count = 0
        print("  |  ".join(parts))


async def main():
    all_stats = {n: NodeStats() for n in NODE_NAMES}
    tasks = [run_node(n, all_stats[n]) for n in NODE_NAMES] + [report(all_stats)]
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("stopped")
