#!/usr/bin/env bash
# download_model.sh — Download pretrained SyncNet and S3FD weights.
# Original source: http://www.robots.ox.ac.uk/~vgg/software/lipsync/

set -e

DATA_DIR="${1:-data}"
mkdir -p "$DATA_DIR"

echo "Downloading SyncNet weights..."
wget -c "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model" \
     -O "$DATA_DIR/syncnet_v2.model"

echo "Downloading S3FD face detector weights..."
wget -c "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth" \
     -O "$DATA_DIR/sfd_face.pth"

echo ""
echo "Done. Weights saved to $DATA_DIR/"
echo "  $DATA_DIR/syncnet_v2.model"
echo "  $DATA_DIR/sfd_face.pth"
