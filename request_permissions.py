#!/usr/bin/env python3
"""Interactive script to request and verify all required macOS permissions for Jarvis.
- Screen Recording: look at screen, vision, OCR
- Accessibility: mouse clicks, mouse movement, typing
- Automation: AppleScript app control (System Events, Safari, Notes, etc.)
"""
import ctypes
import subprocess
import time
import Quartz


def check_accessibility() -> bool:
    try:
        app_services = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
        return bool(app_services.AXIsProcessTrusted())
    except Exception:
        return False


def check_screen_recording() -> bool:
    try:
        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return False


def main():
    print("=" * 60)
    print("       JARVIS macOS PERMISSIONS SETUP & CHECK")
    print("=" * 60)

    # 1. Screen Recording
    screen_ok = check_screen_recording()
    print(f"\n[1] Screen Recording (Vision, OCR, Screen View): {'✓ GRANTED' if screen_ok else '✗ NOT GRANTED'}")
    if not screen_ok:
        print("    -> Requesting Screen Recording access from macOS...")
        Quartz.CGRequestScreenCaptureAccess()
        subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"])
        print("    -> Opened System Settings -> Privacy & Security -> Screen Recording.")
        print("    -> Please toggle ON the switch for Terminal (or iTerm / VS Code / Cursor).")

    # 2. Accessibility
    acc_ok = check_accessibility()
    print(f"\n[2] Accessibility (Mouse Clicks, Cursor Move, Typing): {'✓ GRANTED' if acc_ok else '✗ NOT GRANTED'}")
    if not acc_ok:
        print("    -> Opening System Settings -> Privacy & Security -> Accessibility...")
        subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"])
        print("    -> Please toggle ON the switch for Terminal (or iTerm / VS Code / Cursor).")

    # 3. Automation (System Events / AppleScript)
    print("\n[3] Automation (App Control via AppleScript):")
    auto_ok = False
    try:
        res = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to get name of first process'],
            capture_output=True, text=True, timeout=5
        )
        if res.returncode == 0:
            auto_ok = True
            print("    ✓ GRANTED (Terminal can control System Events)")
        else:
            print(f"    ✗ NOT GRANTED ({res.stderr.strip()})")
            subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation"])
    except Exception as e:
        print(f"    ✗ Error testing automation: {e}")

    print("\n" + "=" * 60)
    if screen_ok and acc_ok and auto_ok:
        print("🎉 ALL PERMISSIONS ARE FULLY GRANTED! Jarvis is ready to control your Mac.")
    else:
        print("⚠️  ACTION REQUIRED:")
        print("Please enable the toggles in the opened System Settings windows.")
        print("Once enabled, you can run `python main.py` or re-run this check.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
