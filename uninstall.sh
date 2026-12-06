#!/usr/bin/env bash
#
# Removes Histoscope from the server.
#
#   sudo bash uninstall.sh            asks before deleting data
#   sudo bash uninstall.sh --purge    deletes everything without asking
#   sudo bash uninstall.sh --keep-data

set -euo pipefail

APP_NAME="histoscope"
APP_DIR="/opt/histoscope"
APP_USER="histoscope"

GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RED="\033[0;31m"; NC="\033[0m"
info() { echo -e "${GREEN}[+]${NC} $*"; }
warn() { echo -e "${YELLOW}[!]${NC} $*"; }

[[ $EUID -eq 0 ]] || { echo -e "${RED}[x]${NC} run as root: sudo bash uninstall.sh"; exit 1; }

MODE="ask"
case "${1:-}" in
    --purge)     MODE="purge" ;;
    --keep-data) MODE="keep" ;;
    "") ;;
    *) echo "usage: sudo bash uninstall.sh [--purge|--keep-data]"; exit 1 ;;
esac

if [[ "$MODE" == "ask" ]]; then
    read -rp "Remove Histoscope from this server? [y/N] " ans
    [[ "$ans" =~ ^[Yy]$ ]] || { echo "cancelled"; exit 0; }
    read -rp "Also delete uploaded images, database and model files? [y/N] " ans
    [[ "$ans" =~ ^[Yy]$ ]] && MODE="purge" || MODE="keep"
fi

info "stopping service"
systemctl stop "$APP_NAME" 2>/dev/null || true
systemctl disable "$APP_NAME" 2>/dev/null || true
rm -f /etc/systemd/system/$APP_NAME.service
systemctl daemon-reload

info "removing nginx site"
DOMAINS=$(grep -oP '(?<=server_name ).*(?=;)' /etc/nginx/sites-available/$APP_NAME 2>/dev/null | head -1 || true)
rm -f /etc/nginx/sites-enabled/$APP_NAME /etc/nginx/sites-available/$APP_NAME
if [[ ! -e /etc/nginx/sites-enabled/default && -e /etc/nginx/sites-available/default ]]; then
    ln -s /etc/nginx/sites-available/default /etc/nginx/sites-enabled/default
fi
nginx -t >/dev/null 2>&1 && systemctl reload nginx || true

if command -v certbot >/dev/null && [[ -n "$DOMAINS" && "$DOMAINS" != "_" ]]; then
    first=$(echo "$DOMAINS" | awk '{print $1}')
    if certbot certificates 2>/dev/null | grep -q "Certificate Name: $first"; then
        info "removing SSL certificate for $first"
        certbot delete --cert-name "$first" --non-interactive >/dev/null 2>&1 || true
    fi
fi

rm -f /usr/local/bin/histoscope

if [[ "$MODE" == "keep" && -d "$APP_DIR" ]]; then
    BACKUP="/root/histoscope-backup-$(date +%Y%m%d-%H%M%S).tar.gz"
    info "saving data and models to $BACKUP"
    tar -czf "$BACKUP" -C "$APP_DIR" data models .env 2>/dev/null || true
fi

info "deleting $APP_DIR"
rm -rf "$APP_DIR"

if id "$APP_USER" &>/dev/null; then
    userdel "$APP_USER" 2>/dev/null || true
fi

echo
info "Histoscope has been removed."
[[ "$MODE" == "keep" ]] && echo "  Backup: $BACKUP"
echo "  nginx, Python and certbot were left installed."
