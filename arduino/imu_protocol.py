"""decode the shared sixteen-byte sensor packet"""

import math
import struct


# keep thigh channels before shin channels for the classifier
NODE_NAMES = ["NanoIMU-Thigh1", "NanoIMU-Shin1"]
CHAR_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"
PACKET = struct.Struct("<I6h")
CSV_HEADER = [
    "host_time_s", "node_us",
    "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s",
]


def parse_packet(data):
    """unpack the board timestamp and convert six sensor axes to si units"""
    if len(data) != PACKET.size:
        raise ValueError(
            f"Unexpected IMU packet length: {len(data)} bytes; "
            f"expected {PACKET.size} bytes from tmp.ino"
        )
    node_us, ax, ay, az, gx, gy, gz = PACKET.unpack(data)
    return node_us, (
        ax * 9.80665 / 1000, ay * 9.80665 / 1000, az * 9.80665 / 1000,
        math.radians(gx / 10), math.radians(gy / 10), math.radians(gz / 10),
    )
