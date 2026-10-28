#!/bin/bash
# =====================================================================
#  JARVIS UNINSTALL SCRIPT
#  Completely stops all running instances and removes all background
#  services, launch agents, and app bundles from your Mac.
# =====================================================================

echo "🛑 Stopping all running Jarvis processes..."
pkill -f "main.py" 2>/dev/null || true
pkill -f "jarvis_launcher" 2>/dev/null || true
pkill -f "Jarvis.app" 2>/dev/null || true

echo "🧹 Unloading and removing any LaunchAgents..."
launchctl unload "$HOME/Library/LaunchAgents/com.jarvis.assistant.plist" 2>/dev/null || true
launchctl unload "$HOME/Library/LaunchAgents/com.jarvis.macassistant.plist" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/com.jarvis.assistant.plist" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/com.jarvis.macassistant.plist" 2>/dev/null || true

echo "🗑️ Removing Jarvis from macOS Login Items..."
osascript -e 'tell application "System Events" to delete (every login item whose name is "Jarvis")' 2>/dev/null || true

echo "🗑️ Removing Jarvis.app bundles..."
rm -rf "$HOME/Applications/Jarvis.app" 2>/dev/null || true
rm -rf "/Applications/Jarvis.app" 2>/dev/null || true

echo "✅ All existing Jarvis installations, services, and background processes have been uninstalled."
