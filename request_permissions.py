#!/usr/bin/env python3
"""Check and request the 5 required macOS permissions: Accessibility, Screen Recording, Input Monitoring, Microphone, Automation."""
from __future__ import annotations

import ctypes
import subprocess
import Quartz


def check_accessibility() -> bool:
    try:
        app_services = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        return bool(app_services.AXIsProcessTrusted())
    except Exception:
        return False


def check_screen_recording() -> bool:
    try:
        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return False


def check_input_monitoring() -> bool:
    try:
        if hasattr(Quartz, "CGPreflightListenEventAccess"):
            return bool(Quartz.CGPreflightListenEventAccess())
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg.CGPreflightListenEventAccess.argtypes = []
        cg.CGPreflightListenEventAccess.restype = ctypes.c_bool
        return bool(cg.CGPreflightListenEventAccess())
    except Exception:
        return False


def request_input_monitoring() -> None:
    try:
        if hasattr(Quartz, "CGRequestListenEventAccess"):
            Quartz.CGRequestListenEventAccess()
            return
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg.CGRequestListenEventAccess.argtypes = []
        cg.CGRequestListenEventAccess.restype = ctypes.c_bool
        cg.CGRequestListenEventAccess()
    except Exception:
        pass


def check_microphone() -> str:
    """Return 'granted', 'denied', 'not_determined', or 'unknown'."""
    try:
        import objc
        objc.loadBundle(
            "AVFoundation",
            {},
            bundle_path="/System/Library/Frameworks/AVFoundation.framework",
        )
        AVCaptureDevice = objc.lookUpClass("AVCaptureDevice")
        # 0=notDetermined, 1=restricted, 2=denied, 3=authorized
        status = int(AVCaptureDevice.authorizationStatusForMediaType_("soun"))
        return {0: "not_determined", 1: "denied", 2: "denied", 3: "granted"}.get(status, "unknown")
    except Exception:
        return "unknown"


def open_privacy_pane(pane: str) -> None:
    subprocess.run(
        ["open", f"x-apple.systempreferences:com.apple.preference.security?{pane}"],
        check=False,
    )


def main() -> None:
    print("=" * 64)
    print("         JARVIS macOS PERMISSIONS CHECK & REQUEST")
    print("=" * 64)

    missing_panes: list[tuple[str, str]] = []

    # 1. Accessibility
    acc_ok = check_accessibility()
    print(f"\n[1] Accessibility (Native AX, Background Clicks, Typing): {'✓ GRANTED' if acc_ok else '✗ NOT GRANTED'}")
    if not acc_ok:
        missing_panes.append(("Accessibility", "Privacy_Accessibility"))

    # 2. Screen Recording
    screen_ok = check_screen_recording()
    print(f"[2] Screen Recording (Frame Delta, OCR, Vision):          {'✓ GRANTED' if screen_ok else '✗ NOT GRANTED'}")
    if not screen_ok:
        try:
            Quartz.CGRequestScreenCaptureAccess()
        except Exception:
            pass
        missing_panes.append(("Screen Recording", "Privacy_ScreenCapture"))

    # 3. Input Monitoring (Global Double-Esc kill switch)
    input_ok = check_input_monitoring()
    print(f"[3] Input Monitoring (Global Double-Esc Kill Switch):     {'✓ GRANTED' if input_ok else '✗ NOT GRANTED'}")
    if not input_ok:
        request_input_monitoring()
        missing_panes.append(("Input Monitoring", "Privacy_ListenEvent"))

    # 4. Microphone
    mic_status = check_microphone()
    mic_ok = mic_status == "granted"
    print(f"[4] Microphone (Voice Commands & Wake Word):              {'✓ GRANTED' if mic_ok else f'✗ {mic_status.upper()}'}")
    if not mic_ok:
        missing_panes.append(("Microphone", "Privacy_Microphone"))

    # 5. Automation (System Events)
    auto_ok = False
    try:
        res = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to get name of first process'],
            capture_output=True,
            text=True,
            timeout=5,
        )
        auto_ok = res.returncode == 0
    except Exception:
        auto_ok = False
    print(f"[5] Automation (AppleScript & Browser DOM Control):       {'✓ GRANTED' if auto_ok else '✗ NOT GRANTED'}")
    if not auto_ok:
        missing_panes.append(("Automation", "Privacy_Automation"))

    print("\n" + "=" * 64)
    if not missing_panes:
        print("🎉 ALL 5 PERMISSIONS ARE GRANTED! Jarvis is ready at full speed.")
    else:
        print(f"⚠️  Opening System Settings for {missing_panes[0][0]}...")
        open_privacy_pane(missing_panes[0][1])
        print("Please toggle ON Jarvis (and your Terminal app) for:")
        for name, _ in missing_panes:
            print(f"  • {name}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
