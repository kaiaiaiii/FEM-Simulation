#!/usr/bin/env bash
# Legt ein Desktop-Icon / Startmenue-Eintrag fuer die FEM-GUI an (Linux).
# Aufruf im Ordner mit fem_gui.py:   bash install_desktop_icon.sh
# Optional anderes Python (z.B. venv):   bash install_desktop_icon.sh /pfad/zu/venv/bin/python
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${1:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-$(command -v python3)}"
[ -x "$PY" ] || { echo "Python nicht gefunden: $PY"; exit 1; }
[ -f "$DIR/fem_gui.py" ] || { echo "fem_gui.py nicht im Ordner $DIR"; exit 1; }
"$PY" -c "import qtpy, pyvista, pyvistaqt" 2>/dev/null || echo "WARNUNG: $PY findet qtpy/pyvista/pyvistaqt nicht (pip install -r requirements.txt)"

LAUNCH="$DIR/fem_start.sh"
cat > "$LAUNCH" <<EOT
#!/usr/bin/env bash
cd "$DIR"
LOG="\${XDG_STATE_HOME:-\$HOME/.local/state}/fem_gui.log"
mkdir -p "\$(dirname "\$LOG")"
exec "$PY" "$DIR/fem_gui.py" "\$@" >>"\$LOG" 2>&1
EOT
chmod +x "$LAUNCH"

APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
F="$APPS/fem-interaktiv.desktop"
cat > "$F" <<EOT
[Desktop Entry]
Type=Application
Name=FEM interaktiv
Comment=FEM-Berechnung mit Netz, Kontakten, Schrauben und Topologieoptimierung
Exec="$LAUNCH" %F
Icon=$DIR/fem_icon.svg
Path=$DIR
Terminal=false
Categories=Science;Engineering;
StartupNotify=true
EOT
chmod +x "$F"

DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [ -d "$DESK" ]; then
  cp "$F" "$DESK/FEM interaktiv.desktop"
  chmod +x "$DESK/FEM interaktiv.desktop"
  command -v gio >/dev/null && gio set "$DESK/FEM interaktiv.desktop" metadata::trusted true 2>/dev/null || true
  echo "Desktop-Icon: $DESK/FEM interaktiv.desktop"
fi
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true
echo "Startmenue-Eintrag: $F"
echo "Fehlerausgaben des Programms: ~/.local/state/fem_gui.log"
