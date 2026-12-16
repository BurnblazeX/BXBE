#pragma once
// --- The row of a sprite's sheet a light sees (lightcards.slang, boxlight.slang) ---

static const float kCardPi = 3.14159265;
static const int kRowFor[4] = {0, 3, 2, 1};  // render/sprites.cpp lpcRow: a facing on screen, LPC's row

// The row a light off along `to` (x, z from the feet) sees of a sprite facing
// `facing` (-1: one row, its own), as lpcRow takes the sun's quarter.
int cardRowSeen(float facing, int own, float2 to) {
  if (facing < 0.0) return own;
  const int turn = int(round(atan2(to.x, to.y) / (kCardPi * 0.5)));
  return kRowFor[(((int(facing) + turn) % 4) + 4) % 4];
}
