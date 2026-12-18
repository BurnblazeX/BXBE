#include "engine/render_cvars.h"

#include <algorithm>
#include <string>
#include <vector>

#include "engine/cvar.h"
#include "engine/gpu_zone.h"
#include "engine/renderer.h"
#include "engine/sim/clock.h"

namespace bxbe {

void addRenderCvars(CvarRegistry& cvars, Renderer& renderer, bool windowed) {
  Cvar& terrainSkip = cvars.addInt("terrain_skip", 0, 0, 524287,
                                   "profiling: leave out parts of the terrain's shading (1 sprite shadows, 2 glass tint, "
                                   "4 box light, 8 textures, 16 the cards against lights only, 32 shadow edge smoothing, 64 the leaves' faces (none drawn), 128 the leaves' noise and cut-outs, 256 the trees' wood, 512/1024/2048 the texel cache's key, insert and shade passes, 4096 the art's far filtering, 8192 PBR's maps and highlights, 16384 its reflection rays, 32768 the glass's sun and lights a texel's once (each pixel works them out instead), 65536 the mirror light, 131072 glass's traced view (the forward blend instead), 262144 the texel cache's coarse keys far off (a key a texel); add them), then read gpuprofile",
                                   CvarSession);
  terrainSkip.onChange([&](Cvar& c) { renderer.setTerrainSkip(static_cast<uint32_t>(c.getInt())); });
  Cvar& fieldView = cvars.addEnum("field_view", "off", {"off", "voxels", "overlay", "bricks", "steps"},
                                  "debug view: Tier B's field, a ray a pixel (voxels alone, half over the picture, "
                                  "each brick a colour, or the march's steps); needs tier b or a",
                                  CvarSession);
  // Tone mapping (Tier B and up): AgX's look and the exposure (WebBXB's defaults).
  Cvar& agxLook = cvars.addEnum("agx_look", "punchy", {"punchy", "base", "custom"},
                                "AgX's look: punchy (contrast 1.1, saturation 1.05), base (1, 1), custom (the sliders)");
  Cvar& agxContrast = cvars.addFloat("agx_contrast", 1.1, 0.5, 2.0, "AgX's contrast (its power)");
  Cvar& agxSaturation = cvars.addFloat("agx_saturation", 1.05, 0.0, 2.0, "AgX's saturation");
  auto agxChanged = [&](Cvar&) { renderer.setAgX(agxContrast.getFloat(), agxSaturation.getFloat()); };
  agxContrast.onChange(agxChanged);
  agxSaturation.onChange(agxChanged);
  agxLook.onChange([&](Cvar& c) {
    if (c.getString() == "punchy") agxContrast.set("1.1"), agxSaturation.set("1.05");
    if (c.getString() == "base") agxContrast.set("1"), agxSaturation.set("1");
  });
  Cvar& exposureFixed = cvars.addFloat("exposure", 0.0, -8.0, 8.0, "the exposure in EV when auto exposure is off");
  Cvar& exposureBias = cvars.addFloat("exposure_bias", -0.5, -4.0, 4.0, "auto exposure: EV added to the metered");
  Cvar& exposureMin = cvars.addFloat("exposure_min", -2.0, -8.0, 0.0, "auto exposure: the darkest it goes (EV)");
  Cvar& exposureMax = cvars.addFloat("exposure_max", 5.0, 0.0, 10.0, "auto exposure: the brightest it goes (EV)");
  Cvar& exposureDark = cvars.addFloat("exposure_dark", 1.5, 0.0, 10.0, "auto exposure: seconds to adapt into the dark");
  Cvar& exposureLight = cvars.addFloat("exposure_light", 0.5, 0.0, 10.0, "auto exposure: seconds to adapt into the light");
  Cvar& exposureLow = cvars.addFloat("exposure_low", 0.1, 0.0, 0.9,
                                     "auto exposure: the darkest share of the picture it leaves out of the meter");
  Cvar& exposureHigh = cvars.addFloat("exposure_high", 0.9, 0.1, 1.0,
                                      "auto exposure: the meter's top (the brightest 1 - this left out: the sun on a window, the sky)");
  Cvar& exposureAnchor = cvars.addFloat("exposure_anchor", 1.0, -2.0, 8.0,
                                        "auto exposure: up to this (EV, about daylight's) it adapts in full; a darker scene "
                                        "only by exposure_adapt of the rest");
  Cvar& exposureAdapt = cvars.addFloat("exposure_adapt", 0.4, 0.0, 1.0,
                                       "auto exposure: the share it adapts past exposure_anchor (0 a dark room stays as dark, "
                                       "1 lit to middle grey)");
  auto exposureChanged = [&, windowed](Cvar&) {
    renderer.setExposure({exposureFixed.getFloat(), exposureBias.getFloat(), exposureMin.getFloat(), exposureMax.getFloat(),
                          exposureDark.getFloat(), exposureLight.getFloat(), exposureLow.getFloat(), exposureHigh.getFloat(),
                          exposureAnchor.getFloat(), exposureAdapt.getFloat(), windowed ? 0.0 : kTickSeconds});
  };
  for (Cvar* c : {&exposureFixed, &exposureBias, &exposureMin, &exposureMax, &exposureDark, &exposureLight, &exposureLow,
                  &exposureHigh, &exposureAnchor, &exposureAdapt}) {
    c->onChange(exposureChanged);
  }
  exposureChanged(exposureFixed);
  Cvar& sunShadow = cvars.addEnum("sun_shadow", "cone", {"cone", "rays", "hard"},
                                  "Tier B's sun: cone (WebBXB's), rays (9, a 3 x 3 grid over the sun's disc and the texel, all a tick), hard (one ray)");
  Cvar& sunSize = cvars.addFloat("sun_size", 0.12, 0.0, 0.5,
                                 "Tier B's sun: its angular diameter in radians, how fast the penumbra widens (a style knob)");
  Cvar& glassSunSize = cvars.addFloat("glass_sun_size", 0.03, 0.0, 0.5,
                                      "Tier B's sun through glass: the disc (radians, at most sun_size) its colour is "
                                      "taken over; smaller keeps a stained window's panes apart further from it");
  auto sunChanged = [&](Cvar&) {
    const std::string& v = sunShadow.getString();
    renderer.setSun(v == "cone" ? SunShadow::Cone : v == "hard" ? SunShadow::Hard : SunShadow::Rays, sunSize.getFloat(), glassSunSize.getFloat());
  };
  Cvar& glassCaustics = cvars.addFloat("glass_caustics", 1.0, 0.0, 4.0,
                                       "Tier B's glass: how strongly its bumps (its normal map) focus the sun and lights "
                                       "through it into caustics, growing with the distance behind it (WebBXB's; 0 none)");
  glassCaustics.onChange([&](Cvar& c) { renderer.setGlassCaustics(c.getFloat()); });
  Cvar& glassGlare = cvars.addEnum("glass_glare", "front", {"off", "front", "back"},
                                   "Tier B's glass in the mirror light (WebBXB's): off, its front face's glare (at its own "
                                   "F0), or its back face's too (a fainter, tinted copy beside it, through the slab twice)");
  Cvar& glassLayers = cvars.addInt("glass_layers", 2, 1, 2,
                                   "Tier B's glass: the panes a view ray refracts through (2: glass seen through glass "
                                   "bends too; 1: the second tints it straight)");
  Cvar& glassDispersion = cvars.addBool("glass_dispersion", false,
                                        "Tier B's glass: red and blue refract at the index x (1 -/+ 0.02), green at it "
                                        "(WebBXB's; stylised, three walks a texel)");
  Cvar& reflectRough = cvars.addBool("reflect_rough", true,
                                     "Tier B's PBR reflections: each texel's ray drawn from its GGX lobe, reused with its "
                                     "neighbours' and kept over frames, up to alpha 0.55 (0: one mirror ray, up to 0.45)");
  reflectRough.onChange([&](Cvar& c) { renderer.setReflectRough(c.getBool()); });
  auto glassViewChanged = [&](Cvar&) { renderer.setGlassView(static_cast<int>(glassLayers.getInt()), glassDispersion.getBool()); };
  glassLayers.onChange(glassViewChanged);
  glassDispersion.onChange(glassViewChanged);
  glassGlare.onChange([&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setGlassGlare(v == "off" ? 0 : v == "back" ? 2 : 1);
  });
  sunShadow.onChange(sunChanged);
  sunSize.onChange(sunChanged);
  glassSunSize.onChange(sunChanged);
  Cvar& sunMap = cvars.addEnum("sun_map", "8", {"off", "hard", "4", "6", "8"},
                               "Tier B's far sun shadow, past the field (a depth map from the sun, WebBXB's): off (the "
                               "march goes all the way), hard (one tap), or softened over a grid this wide at most");
  auto sunMapChanged = [&](Cvar&) {
    const std::string& v = sunMap.getString();
    renderer.setSunMap(v == "off" ? -1 : v == "hard" ? 0 : std::stoi(v));
  };
  sunMap.onChange(sunMapChanged);
  Cvar& sunSlices = cvars.addInt("sun_slices", 8, 1, 64,
                                 "Tier B's texel cache: a texel whose kept sun went stale (the sun turned, the world changed) "
                                 "is marched again a frame in this many (newly seen ones at once)");
  Cvar& skySlices = cvars.addInt("sky_slices", 4, 1, 64,
                                 "Tier B's texel cache: a texel's sky rays fire a frame in this many (every frame while it has "
                                 "few: newly seen, or the world changed)");
  auto slicesChanged = [&](Cvar&) {
    renderer.setTexelSlices(static_cast<int>(sunSlices.getInt()), static_cast<int>(skySlices.getInt()));
  };
  sunSlices.onChange(slicesChanged);
  skySlices.onChange(slicesChanged);
  Cvar& giStrength = cvars.addFloat("gi_strength", 1, 0, 8,
                                  "Tier B's GI: a gain on the bounce you see (the light that goes round stays physical)");
  Cvar& giFloor = cvars.addFloat("gi_floor", 0.05, 0, 0.5,
                               "Tier B's GI: a share of the sky's ambient left however shut in (GI off has 0.1)");
  Cvar& giSlices = cvars.addInt("gi_slices", 2, 1, 64,
                                "Tier B's GI: a surface cache entry is lit a frame in at least this many (new ones at once)");
  Cvar& giHz = cvars.addFloat("gi_hz", -1, -1, 1000,
                              "Tier B's GI: about how often a second an entry is lit, so a high frame rate spreads it over "
                              "more frames (up to 8); 0 keeps gi_slices, -1 the tier's own (30; Tier A 120)");
  Cvar& giView = cvars.addEnum("gi_view", "off", {"off", "bounce", "entries"},
                               "debug view (Tier B's GI): the bounce alone on a grey surface, or the light leaving the "
                               "surface cache's entries (the half-metre faces the bounce comes from)",
                               CvarSession);
  auto giChanged = [&](Cvar&) {
    const std::string& v = giView.getString();
    renderer.setGI(giStrength.getFloat(), giFloor.getFloat(), static_cast<int>(giSlices.getInt()), v == "bounce" ? 1 : v == "entries" ? 2 : 0,
                   giHz.getFloat());
  };
  giStrength.onChange(giChanged);
  giFloor.onChange(giChanged);
  giSlices.onChange(giChanged);
  giHz.onChange(giChanged);
  giView.onChange(giChanged);
  giChanged(giView);
  Cvar& giBudget = cvars.addFloat("gi_budget", -1, -1, 100000,
                                  "Tier B's GI: the rays a frame its entries' updates may fire, in thousands; a view with more "
                                  "entries lights them over more frames (0 no budget, -1 the tier's own)");
  Cvar& giBudgetHz = cvars.addFloat("gi_budget_hz", 20, 1, 1000,
                                    "Tier B's GI: gi_budget spreads an entry's updates out to at most this few a second");
  auto giBudgetChanged = [&](Cvar&) { renderer.setGIBudget(giBudget.getFloat(), giBudgetHz.getFloat()); };
  giBudget.onChange(giBudgetChanged);
  giBudgetHz.onChange(giBudgetChanged);
  giBudgetChanged(giBudget);
  Cvar& floodStrength = cvars.addFloat("flood_strength", 1, 0, 8, "Tier C's GI (flood): a gain on the bounce you see");
  Cvar& floodHz = cvars.addFloat("flood_hz", 30, 1, 240, "Tier C's GI (flood): how often a second its light moves on a step");
  Cvar& floodCells = cvars.addEnum("flood_cells", "metre", {"metre", "half"},
                                   "Tier C's GI (flood): its cells' size; half a metre shows more and reaches half as far");
  auto floodChanged = [&](Cvar&) { renderer.flood().set(floodStrength.getFloat(), floodHz.getFloat(), floodCells.getString() == "half"); };
  floodStrength.onChange(floodChanged);
  floodHz.onChange(floodChanged);
  floodCells.onChange(floodChanged);
  floodChanged(floodHz);
  Cvar& giLevelPx = cvars.addFloat("gi_level_px", 16, 0, 256,
                                   "Tier B's GI: far off its entries go a level coarser (a tile's face, then three tiles') "
                                   "where a half-metre one would show fewer pixels high than this; 0 keeps them all half a metre");
  giLevelPx.onChange([&](Cvar& c) { renderer.setGILevelPixels(c.getFloat()); });
  renderer.setGILevelPixels(giLevelPx.getFloat());
  Cvar& giCascades = cvars.addBool("gi_cascades", false,
                                   "Tier B's GI, experimental: radiance cascades on its levels: each entry's rays march only "
                                   "their own interval (2 m, then 6 m), and the next level's light per direction comes in past "
                                   "it (smoother, but about 10% darker and dark on small faces such as a stair's risers)");
  giCascades.onChange([&](Cvar& c) { renderer.setGICascades(c.getBool()); });
  renderer.setGICascades(giCascades.getBool());
  // BXSS's presets: the scene's scale a side (DLSS's and FSR's usual steps).
  Cvar& bxss = cvars.addEnum("bxss", "off",
                             {"off", "bxaa", "ultra_quality", "quality", "balanced", "performance", "ultra_performance", "custom"},
                             "BXSS, Box Super Sampling: the scene drawn smaller and each pixel rebuilt from the faces seen and "
                             "their texels, every tier: ultra_quality 0.75 a side, quality 0.67, balanced 0.58, performance "
                             "0.5, ultra_performance 0.33, bxaa the full size (its smoothing alone), custom render_scale; off "
                             "shows render_scale as it is");
  auto bxssChanged = [&](Cvar& c) {
    static constexpr std::pair<const char*, double> kScales[] = {
        {"bxaa", 1}, {"ultra_quality", 0.75}, {"quality", 0.67}, {"balanced", 0.58}, {"performance", 0.5}, {"ultra_performance", 0.33}};
    double scale = 0;
    for (const auto& [name, s] : kScales) {
      if (c.getString() == name) scale = s;
    }
    renderer.setBxss(c.getString() != "off", scale);
  };
  bxss.onChange(bxssChanged);
  bxssChanged(bxss);
  Cvar& bxssView = cvars.addBool("bxss_view", false,
                                 "debug view: how BXSS rebuilt each pixel: green its own texel's colour, yellow its texel with a "
                                 "neighbour's light, magenta its texel's from a frame before (bxss_temporal), red nothing hit, "
                                 "blue not a face (shown as drawn)",
                                 CvarSession);
  bxssView.onChange([&](Cvar& c) { renderer.setBxssView(c.getBool() ? 1 : 0); });
  Cvar& bxssEdges = cvars.addEnum("bxss_edges", "half", {"off", "half", "one"},
                                  "BXSS: the edges between texels smoothed over half a pixel or one of the picture's, never "
                                  "more (a look; off: each pixel one texel's colour)");
  Cvar& bxssSmooth = cvars.addBool("bxss_smooth", true, "BXSS: the faces' ends (a block against what's behind it) smoothed over a pixel");
  auto bxssLook = [&](Cvar&) {
    const std::string& v = bxssEdges.getString();
    renderer.setBxssLook(v == "one" ? 1.0 : v == "half" ? 0.5 : 0.0, bxssSmooth.getBool());
  };
  bxssEdges.onChange(bxssLook);
  bxssSmooth.onChange(bxssLook);
  bxssLook(bxssEdges);
  Cvar& bxssLite = cvars.addBool("bxss_lite", false,
                                 "BXSS: only the blocks' faces rebuilt, everything else as the small draw has it; no smoothing, no "
                                 "BXSS-T (a phone's, where the whole of it costs too much)");
  bxssLite.onChange([&](Cvar& c) { renderer.setBxssLite(c.getBool()); });
  renderer.setBxssLite(bxssLite.getBool());
  Cvar& bxssTemporal = cvars.addBool("bxss_temporal", false,
                                     "BXSS-T: the small draw's pixels at another place each frame, and a texel none of them saw "
                                     "this frame shown as it was last seen, found by its identity (nothing is smeared)");
  auto bxssTemporalChanged = [&](Cvar& c) { renderer.setBxssTemporal(c.getBool()); };
  bxssTemporal.onChange(bxssTemporalChanged);
  bxssTemporalChanged(bxssTemporal);
  Cvar& texelQuality = cvars.addEnum("texel_quality", "high", {"high", "medium", "low"},
                                     "Tier B's texel quality: the light (sun, sky, lights, GI, reflections, mirrors, "
                                     "glass) worked out a texel at a time (high), or for blocks of 2 x 2 (medium) or "
                                     "3 x 3 texels (low); the art stays each pixel's");
  auto texelQualityChanged = [&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setTexelQuality(v == "low" ? 3 : v == "medium" ? 2 : 1);
  };
  texelQuality.onChange(texelQualityChanged);
  Cvar& asyncRays = cvars.addBool("async_rays", true,
                                  "Tier B: the rays (sun, sky, lights, reflections, glass, GI, the rigs' light) on the GPU's "
                                  "compute queue beside the frames, where it has one; off, in each frame");
  Cvar& asyncRaysA = cvars.addBool("async_rays_a", false,
                                   "async_rays for Tier A: its rays run in each frame, so the light and the reflections "
                                   "keep up with what moves; on, beside the frames (a higher frame rate, older light)");
  auto asyncChanged = [&](Cvar&) { renderer.setAsyncRays(asyncRays.getBool(), asyncRaysA.getBool()); };
  asyncRays.onChange(asyncChanged);
  asyncRaysA.onChange(asyncChanged);
  Cvar& lightHz = cvars.addFloat("light_hz", -1, -1, 1000,
                                 "with the rays beside the frames: how often a second the rays run at most, the texels' light put together "
                                 "only as often (0: one lot after another, the texels' light every frame); -1 the texel "
                                 "quality's own: high 0, medium 120, low 90");
  lightHz.onChange([&](Cvar& c) { renderer.setLightHz(c.getFloat()); });
  renderer.setLightHz(lightHz.getFloat());
  Cvar& gpuSerial = cvars.addBool("gpu_serial", false,
                                  "profiling: a full barrier round every GPU zone outside a render pass, so trace's "
                                  "zones are each pass's own time (slower: measure with it, never judge fps by it)",
                                  CvarSession);
  gpuSerial.onChange([](Cvar& c) { setGpuSerial(c.getBool()); });
  texelQualityChanged(texelQuality);
  Cvar& pbrView = cvars.addEnum("pbr_view", "off", {"off", "normals", "specular", "reflect", "mirror"},
                                "debug view (Tier B's PBR): the bumped normals as colour, the specular (F0 red, roughness "
                                "green, metal blue), the highlights and reflections alone, or the mirror light alone (on grey)",
                                CvarSession);
  auto pbrViewChanged = [&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setPbrView(v == "normals" ? 1 : v == "specular" ? 2 : v == "reflect" ? 3 : v == "mirror" ? 4 : 0);
  };
  pbrView.onChange(pbrViewChanged);
  Cvar& glassView = cvars.addEnum("glass_view", "off", {"off", "path", "thickness", "through", "reflect", "sun"},
                                  "Tier B's glass (WebBXB's views, the texel cache's): path (how each glass texel's ray "
                                  "through ended: red a frame from inside, green out, blue out after reflecting inside, "
                                  "cyan through two panes, white trapped, grey no glass behind), thickness (metres in "
                                  "glass, white at two blocks), through (what comes through alone), reflect (its "
                                  "reflection alone), sun (every texel's sun times the glass's tint and caustics on its "
                                  "way, grey where it's open); pbr_view mirror shows its glare",
                                  CvarSession);
  glassView.onChange([&](Cvar& c) {
    static const std::vector<std::string> names{"off", "path", "thickness", "through", "reflect", "sun"};
    renderer.setGlassDebugView(static_cast<int>(std::find(names.begin(), names.end(), c.getString()) - names.begin()));
  });
  Cvar& traceView = cvars.addEnum("trace_view", "off", {"off", "texels", "hits", "distance", "normals"},
                                  "Tier B's traced texels (WebBXB's texel lock and reflection hits): texels (a colour "
                                  "each: what the light is worked out for), or on each texel smooth enough to send a "
                                  "reflection ray, and on glass, what that ray hit: hits (the hit texel's own colour, "
                                  "unlit; flat blue the sky), distance (white at 16 m, red the sky), normals (the hit "
                                  "face's way); near black: no ray from there",
                                  CvarSession);
  traceView.onChange([&](Cvar& c) {
    static const std::vector<std::string> names{"off", "texels", "hits", "distance", "normals"};
    renderer.setTraceView(static_cast<int>(std::find(names.begin(), names.end(), c.getString()) - names.begin()));
  });
  pbrViewChanged(pbrView);
  fieldView.onChange([&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setFieldView(v == "voxels"    ? FieldView::Voxels
                          : v == "overlay" ? FieldView::Overlay
                          : v == "bricks"  ? FieldView::Bricks
                          : v == "steps"   ? FieldView::Steps
                                           : FieldView::Off);
  });
}

}  // namespace bxbe
