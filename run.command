#!/bin/bash

# Zjistí, kde se tento skript nachází (aby to fungovalo odkudkoliv)
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Přejde do složky s aplikací
cd "$DIR"

# Spustí aplikaci pomocí venv Pythonu
# --server.headless true zabrání otevření dalšího okna v prohlížeči, pokud už běží, 
# ale pro jistotu to necháme standardně, aby se otevřelo.
echo "Spouštím Intelligent Document Converter..."
venv/bin/python -m streamlit run app.py

# Nechá okno terminálu otevřené, kdyby nastala chyba, aby si ji uživatel mohl přečíst
read -p "Stiskněte Enter pro ukončení..."
