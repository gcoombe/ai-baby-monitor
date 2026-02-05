#!/bin/bash
# Install MediaMTX RTSP server

set -e

VERSION="v1.9.0"
INSTALL_DIR="$HOME/mediamtx"

echo "Installing MediaMTX RTSP Server..."

# Detect platform
OS=$(uname -s)
ARCH=$(uname -m)

if [ "$OS" = "Darwin" ]; then
    if [ "$ARCH" = "x86_64" ]; then
        PLATFORM="darwin_amd64"
    elif [ "$ARCH" = "arm64" ]; then
        PLATFORM="darwin_arm64"
    fi
elif [ "$OS" = "Linux" ]; then
    if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
        PLATFORM="linux_arm64v8"
    elif [ "$ARCH" = "armv7l" ]; then
        PLATFORM="linux_armv7"
    elif [ "$ARCH" = "x86_64" ]; then
        PLATFORM="linux_amd64"
    fi
else
    echo "Unsupported platform: $OS $ARCH"
    exit 1
fi

echo "Detected platform: $PLATFORM"

# Create installation directory
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

# Download
FILENAME="mediamtx_${VERSION}_${PLATFORM}.tar.gz"
URL="https://github.com/bluenviron/mediamtx/releases/download/${VERSION}/${FILENAME}"

echo "Downloading from $URL..."
curl -LO "$URL"

# Extract
echo "Extracting..."
tar -xzf "$FILENAME"
rm "$FILENAME"

# Make executable
chmod +x mediamtx

echo ""
echo "✅ MediaMTX installed successfully to: $INSTALL_DIR"
echo ""
echo "To start the server:"
echo "  cd $INSTALL_DIR"
echo "  ./mediamtx"
echo ""
echo "RTSP streams will be available at: rtsp://localhost:8554/<stream-name>"
echo ""
echo "Configure your Eufy camera to send to: rtsp://$(hostname):8554/baby"
echo ""
