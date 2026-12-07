#!/usr/bin/env bash
#
# Histoscope installer for Ubuntu / Debian servers.
#
#   sudo bash install.sh
#   sudo bash install.sh --domain example.com --email you@example.com
#
# Sets up: Python venv, systemd service (auto-start on boot), nginx reverse
# proxy and an optional free SSL certificate from Let's Encrypt.

set -euo pipefail

APP_NAME="histoscope"
APP_DIR="/opt/histoscope"
APP_USER="histoscope"
APP_PORT="8000"
REPO_URL="https://github.com/amor7/anilogy.git"
BRANCH="main"

DOMAIN=""
EMAIL=""
ADMIN_PASSWORD=""
NO_SSL=0
SSL_OK=0
NO_AI=0

GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RED="\033[0;31m"; NC="\033[0m"
info()  { echo -e "${GREEN}[+]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }
fail()  { echo -e "${RED}[x]${NC} $*" >&2; exit 1; }

usage() {
    cat <<EOF
Usage: sudo bash install.sh [options]

  --domain NAME        domain name (e.g. example.com). Without it the site is
                       served on the server IP over plain HTTP.
  --email ADDRESS      email for the Let's Encrypt certificate
  --password PASS      admin panel password (asked interactively if omitted)
  --port PORT          internal app port (default: 8000)
  --no-ssl             skip the SSL certificate
  --no-ai              skip the pathology foundation model (saves ~2 GB RAM;
                       only the small colon-tissue model will be used)
  -h, --help           show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --domain)   DOMAIN="$2"; shift 2 ;;
        --email)    EMAIL="$2"; shift 2 ;;
        --password) ADMIN_PASSWORD="$2"; shift 2 ;;
        --port)     APP_PORT="$2"; shift 2 ;;
        --no-ssl)   NO_SSL=1; shift ;;
        --no-ai)    NO_AI=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *) fail "unknown option: $1 (see --help)" ;;
    esac
done

[[ $EUID -eq 0 ]] || fail "run this script as root: sudo bash install.sh"
command -v apt-get >/dev/null || fail "only Ubuntu / Debian are supported"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- questions ----------

if [[ -z "$DOMAIN" && -t 0 ]]; then
    read -rp "Domain name (leave empty to use the server IP): " DOMAIN
fi
DOMAIN="${DOMAIN#http://}"; DOMAIN="${DOMAIN#https://}"; DOMAIN="${DOMAIN%%/*}"

if [[ -n "$DOMAIN" && $NO_SSL -eq 0 && -z "$EMAIL" && -t 0 ]]; then
    read -rp "Email for the SSL certificate (leave empty to skip SSL): " EMAIL
fi

if [[ -z "$ADMIN_PASSWORD" ]]; then
    if [[ -f "$APP_DIR/.env" ]]; then
        ADMIN_PASSWORD="__keep__"
    elif [[ -t 0 ]]; then
        while true; do
            read -rsp "Admin panel password: " ADMIN_PASSWORD; echo
            [[ ${#ADMIN_PASSWORD} -ge 8 ]] && break
            warn "password must be at least 8 characters"
        done
    else
        ADMIN_PASSWORD="$(openssl rand -base64 12)"
        warn "generated admin password: $ADMIN_PASSWORD"
    fi
fi

# ---------- packages ----------

info "installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip git nginx curl openssl unzip >/dev/null

PY_OK=$(python3 -c 'import sys; print(int(sys.version_info >= (3, 9)))')
[[ "$PY_OK" == "1" ]] || fail "Python 3.9 or newer is required"

# ---------- user and files ----------

if ! id "$APP_USER" &>/dev/null; then
    info "creating system user $APP_USER"
    useradd --system --home "$APP_DIR" --shell /usr/sbin/nologin "$APP_USER"
fi

if [[ -f "$SCRIPT_DIR/app/main.py" && "$SCRIPT_DIR" != "$APP_DIR" ]]; then
    info "copying project files to $APP_DIR"
    mkdir -p "$APP_DIR"
    cp -r "$SCRIPT_DIR/." "$APP_DIR/"
elif [[ ! -f "$APP_DIR/app/main.py" ]]; then
    info "downloading project from $REPO_URL"
    git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

mkdir -p "$APP_DIR/data" "$APP_DIR/models"

# ---------- python environment ----------

info "setting up Python environment (this may take a few minutes)"
[[ -d "$APP_DIR/venv" ]] || python3 -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install -q --upgrade pip
"$APP_DIR/venv/bin/pip" install -q -r "$APP_DIR/requirements.txt"

if [[ $NO_AI -eq 0 ]]; then
    MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
    [[ $MEM_MB -lt 3000 ]] && warn "server has ${MEM_MB} MB RAM; at least 3 GB is recommended for the AI model"
    info "installing PyTorch (CPU) and open_clip - this is a large download"
    "$APP_DIR/venv/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
    "$APP_DIR/venv/bin/pip" install -q -r "$APP_DIR/requirements-ai.txt"
    info "downloading the pathology foundation model (~600 MB)"
    if ! "$APP_DIR/venv/bin/python" "$APP_DIR/scripts/fetch_foundation.py" --out "$APP_DIR/models/quiltnet"; then
        warn "model download failed - see the message above. After copying the file run: sudo histoscope restart"
    fi
fi

# ---------- configuration ----------

if [[ "$ADMIN_PASSWORD" != "__keep__" ]]; then
    info "writing configuration"
    SECRET="$(openssl rand -hex 32)"
    cat > "$APP_DIR/.env" <<EOF
SITE_TITLE=هیستواسکوپ
ADMIN_PASSWORD=$ADMIN_PASSWORD
SECRET_KEY=$SECRET
MAX_UPLOAD_MB=15
TOP_K=5
EOF
else
    info "keeping existing configuration ($APP_DIR/.env)"
fi
chmod 600 "$APP_DIR/.env"
chown -R "$APP_USER:$APP_USER" "$APP_DIR"

# ---------- systemd service ----------

info "creating systemd service (starts automatically after reboot)"
# one worker: the AI model is large and the image bank lives in memory
WORKERS=1
cat > /etc/systemd/system/$APP_NAME.service <<EOF
[Unit]
Description=Histoscope histology classification web app
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$APP_USER
Group=$APP_USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $APP_PORT --workers $WORKERS --proxy-headers
Restart=always
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "$APP_NAME" >/dev/null 2>&1
systemctl restart "$APP_NAME"

# ---------- nginx ----------

info "configuring nginx"
SERVER_NAMES="_"
if [[ -n "$DOMAIN" ]]; then
    SERVER_NAMES="$DOMAIN"
    # add www only for a root domain (example.com), never for sub.example.com,
    # and only when its DNS record actually exists
    if [[ "$DOMAIN" != www.* && "$(tr -cd '.' <<< "$DOMAIN" | wc -c)" -eq 1 ]] \
        && getent hosts "www.$DOMAIN" >/dev/null 2>&1; then
        SERVER_NAMES="$DOMAIN www.$DOMAIN"
    fi
fi

cat > /etc/nginx/sites-available/$APP_NAME <<EOF
server {
    listen 80;
    listen [::]:80;
    server_name $SERVER_NAMES;

    client_max_body_size 20M;

    location / {
        proxy_pass http://127.0.0.1:$APP_PORT;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 120s;
    }
}
EOF

ln -sf /etc/nginx/sites-available/$APP_NAME /etc/nginx/sites-enabled/$APP_NAME
[[ -z "$DOMAIN" ]] && rm -f /etc/nginx/sites-enabled/default
nginx -t >/dev/null 2>&1 || fail "nginx configuration test failed (run: nginx -t)"
systemctl enable nginx >/dev/null 2>&1
systemctl reload nginx || systemctl restart nginx

if command -v ufw >/dev/null && ufw status | grep -q "Status: active"; then
    info "opening ports 80 and 443 in the firewall"
    ufw allow 'Nginx Full' >/dev/null
fi

# ---------- SSL ----------

if [[ -n "$DOMAIN" && -n "$EMAIL" && $NO_SSL -eq 0 ]]; then
    info "requesting SSL certificate for $SERVER_NAMES"
    apt-get install -y -qq certbot python3-certbot-nginx >/dev/null
    CERT_ARGS=()
    for n in $SERVER_NAMES; do CERT_ARGS+=(-d "$n"); done
    if certbot --nginx --non-interactive --agree-tos --redirect -m "$EMAIL" "${CERT_ARGS[@]}"; then
        info "SSL enabled (renews automatically)"
        SSL_OK=1
    elif [[ ${#CERT_ARGS[@]} -gt 2 ]] && certbot --nginx --non-interactive --agree-tos \
            --redirect -m "$EMAIL" -d "$DOMAIN"; then
        info "SSL enabled for $DOMAIN only (renews automatically)"
        SSL_OK=1
    else
        warn "SSL request failed. Make sure the domain's A record points to this server, then run:"
        warn "  sudo certbot --nginx ${CERT_ARGS[*]}"
    fi
fi

# ---------- helper command ----------

install -m 755 "$APP_DIR/scripts/histoscope" /usr/local/bin/histoscope 2>/dev/null || true

# ---------- health check ----------

sleep 3
if curl -fs "http://127.0.0.1:$APP_PORT/api/status" >/dev/null; then
    info "application is running"
else
    warn "application did not respond yet. Check logs with: journalctl -u $APP_NAME -n 50"
fi

if [[ -n "$DOMAIN" ]]; then
    PROTO="http"; [[ $SSL_OK -eq 1 ]] && PROTO="https"
    URL="$PROTO://$DOMAIN"
else
    URL="http://$(curl -fs4 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')"
fi

echo
echo "=============================================================="
echo -e " ${GREEN}Installation complete${NC}"
echo "  Site:         $URL"
echo "  Admin panel:  $URL/admin"
echo "  Files:        $APP_DIR"
echo
if [[ ! -f "$APP_DIR/models/model.onnx" ]]; then
    echo -e " ${YELLOW}Model files are missing.${NC} Copy model.onnx and meta.json to:"
    echo "  $APP_DIR/models/   then run:  sudo histoscope restart"
    echo
fi
echo "  Manage with:  sudo histoscope {status|restart|logs|update|backup}"
echo "=============================================================="
