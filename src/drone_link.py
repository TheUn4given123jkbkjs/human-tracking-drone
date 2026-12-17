"""Facade tương thích ngược cho `src.drone_link` -> `src.models.c2`."""

from src.models.c2.discovery import (
    _build_wlan_profile_xml,
    connect_wifi_ssid,
    discover_udp_drones,
    parse_netsh_wlan_networks,
    scan_drones_and_wifi,
    scan_wifi_networks,
)
from src.models.c2.transports import (
    BaseDroneLink,
    DroneLinkFactory,
    LocalMockDroneLink,
    UDPJsonDroneLink,
)

__all__ = [
    "BaseDroneLink",
    "DroneLinkFactory",
    "LocalMockDroneLink",
    "UDPJsonDroneLink",
    "_build_wlan_profile_xml",
    "connect_wifi_ssid",
    "discover_udp_drones",
    "parse_netsh_wlan_networks",
    "scan_drones_and_wifi",
    "scan_wifi_networks",
]
