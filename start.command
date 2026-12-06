#!/bin/sh
# Billing me softly (macOS): dvoklik u Finderu otvara Terminal i pokreće start.sh.
cd "$(dirname "$0")" || exit 1
./start.sh "$@"
status=$?
if [ "$status" -ne 0 ]; then
  printf "Pritisni Enter za zatvaranje..."
  read -r _
fi
exit "$status"
