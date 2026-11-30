#!/bin/bash
# =====================================================================
#  JARVIS PERMANENT APP INSTALLER FOR macOS
#  Creates a native macOS Application bundle (Jarvis.app)
#  - Runs permanently in the background without needing Terminal
#  - Retains full macOS permissions (Microphone, Accessibility, Screen)
#  - Automatically starts on system boot / login
# =====================================================================

set -e

PROJECT_DIR="/Users/aryangoyal/Desktop/Machine Learning/ai_assiss"
LOCAL_APP="$PROJECT_DIR/Jarvis.app"
USER_APP="$HOME/Applications/Jarvis.app"

echo "============================================================"
echo "         INSTALLING JARVIS AS PERMANENT macOS APP"
echo "============================================================"

# 1. Stop any currently running instances
echo "🛑 Stopping existing instances..."
pkill -f "main.py" 2>/dev/null || true
pkill -f "jarvis_launcher" 2>/dev/null || true
pkill -f "Jarvis.app" 2>/dev/null || true

# 2. Build .app bundle in project directory
echo "📦 Building macOS App bundle at $LOCAL_APP..."
rm -rf "$LOCAL_APP"
mkdir -p "$LOCAL_APP/Contents/MacOS"
mkdir -p "$LOCAL_APP/Contents/Resources"

# 3. Copy custom Jarvis app icon (fallback to system icon if missing)
if [ -f "$PROJECT_DIR/assets/AppIcon.icns" ]; then
    cp "$PROJECT_DIR/assets/AppIcon.icns" "$LOCAL_APP/Contents/Resources/AppIcon.icns"
elif [ -f "/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericApplicationIcon.icns" ]; then
    cp "/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericApplicationIcon.icns" "$LOCAL_APP/Contents/Resources/AppIcon.icns"
fi

# 4. Write Info.plist with explicit permission descriptions
cat << 'EOF' > "$LOCAL_APP/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>jarvis_launcher</string>
    <key>CFBundleIdentifier</key>
    <string>com.jarvis.macassistant</string>
    <key>CFBundleName</key>
    <string>Jarvis</string>
    <key>CFBundleDisplayName</key>
    <string>Jarvis</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.productivity</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Jarvis requires microphone access to hear wake words and execute your voice commands.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Jarvis requires speech recognition to transcribe your requests accurately.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>Jarvis requires screen recording access to see and interact with your screen.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Jarvis requires automation access to control macOS applications and settings.</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

# 5. Build native embedded-Python executable (single Jarvis Dock app, no duplicate Python icon)
PY_FW_HDR="/Library/Frameworks/Python.framework/Versions/3.12/include/python3.12"
PY_FW_LIB="/Library/Frameworks/Python.framework/Versions/3.12/Python"
if command -v clang >/dev/null 2>&1 && [ -f "$PROJECT_DIR/scratch_build/jarvis_launcher.c" ] && [ -f "$PY_FW_LIB" ]; then
    clang -arch arm64 -O2 -I"$PY_FW_HDR" "$PY_FW_LIB" \
        "$PROJECT_DIR/scratch_build/jarvis_launcher.c" \
        -o "$LOCAL_APP/Contents/MacOS/jarvis_launcher"
else
    cat << EOF > "$LOCAL_APP/Contents/MacOS/jarvis_launcher"
#!/bin/bash
PROJECT_DIR="$PROJECT_DIR"
cd "\$PROJECT_DIR" || exit 1
export PATH="/usr/local/bin:/opt/homebrew/bin:\$PATH"
mkdir -p "\$PROJECT_DIR/data"
exec /usr/bin/arch -arm64 "\$PROJECT_DIR/.venv/bin/python" "\$PROJECT_DIR/main.py" >> "\$PROJECT_DIR/data/jarvis_app.log" 2>&1
EOF
fi

chmod +x "$LOCAL_APP/Contents/MacOS/jarvis_launcher"
touch "$LOCAL_APP"

# 6. Try copying to ~/Applications if accessible
TARGET_APP="$LOCAL_APP"
if mkdir -p "$HOME/Applications" 2>/dev/null && cp -R "$LOCAL_APP" "$USER_APP" 2>/dev/null; then
    TARGET_APP="$USER_APP"
    echo "✓ Installed to $USER_APP"
else
    echo "✓ App bundle built at $LOCAL_APP"
fi

# 7. Register in macOS Login Items so it starts automatically when turning on the Mac
echo "⚙️ Adding Jarvis to macOS Login Items (starts on Mac boot/login)..."
osascript -e 'tell application "System Events" to delete (every login item whose name is "Jarvis")' 2>/dev/null || true
osascript -e "tell application \"System Events\" to make login item at end with properties {name:\"Jarvis\", path:\"$TARGET_APP\", hidden:false}" 2>/dev/null || true

# 8. Request macOS system permissions
echo "🔒 Checking macOS permissions..."
"$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/request_permissions.py" 2>/dev/null || true

# 9. Launch Jarvis.app
echo "🚀 Launching Jarvis.app..."
[ -z "$NO_LAUNCH" ] && open "$TARGET_APP" 2>/dev/null || true

echo "============================================================"
echo "🎉 Jarvis has been permanently built as a native Mac App!"
echo "📍 App Path: $TARGET_APP"
echo "🔄 Auto-starts: Configured in Login Items on system boot/login"
echo "⚡ Permanent: Terminal can be closed, Jarvis remains active"
echo "🪟 App window: Dock icon + chat window (legacy notch: main.py --notch)"
echo "📝 Live Logs: tail -f data/jarvis_app.log"
echo "============================================================"
