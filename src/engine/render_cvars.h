#pragma once
// --- The renderer's settings as cvars ---
//
// Tone mapping, exposure, Tier B's sun, glass, PBR, GI, texel quality and the
// debug views: each cvar wired to its Renderer setter (and set once now where
// the renderer needs it before the config is read). main.cpp calls it once.
namespace bxbe {

class CvarRegistry;
class Renderer;

void addRenderCvars(CvarRegistry& cvars, Renderer& renderer, bool windowed);

}  // namespace bxbe
