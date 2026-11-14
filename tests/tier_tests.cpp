// --- Tiers and the device pick, on made-up devices ---
#include <doctest/doctest.h>

#include <algorithm>

#include "engine/caps.h"
#include "engine/tier.h"

using namespace bxbe;

namespace {

// The Adreno 610 class: Vulkan 1.1, one graphics+compute queue, nothing else.
DeviceCaps phone() {
  DeviceCaps c;
  c.name = "Adreno (TM) 610";
  c.type = "integrated";
  c.apiVersion = VK_MAKE_API_VERSION(0, 1, 1, 128);
  c.queueFamily = 0;
  c.present = true;
  return c;
}

DeviceCaps rtx() {
  DeviceCaps c = phone();
  c.name = "NVIDIA GeForce RTX 5060 Ti";
  c.type = "discrete";
  c.discrete = true;
  c.apiVersion = VK_MAKE_API_VERSION(0, 1, 4, 312);
  c.accelerationStructure = c.rayQuery = c.bufferDeviceAddress = c.deferredHostOperations = true;
  c.deviceLocalBytes = 16ull << 30;
  return c;
}

bool mentions(const std::vector<std::string>& words, const std::string& w) {
  return std::find(words.begin(), words.end(), w) != words.end();
}

}  // namespace

TEST_CASE("tier names round trip, any case") {
  for (Tier t : {Tier::C, Tier::B, Tier::A}) {
    CHECK(parseTier(tierName(t)) == t);
    CHECK(parseTier(tierKey(t)) == t);
  }
  CHECK(std::string(tierName(Tier::A)) == "Tier A");
  CHECK(parseTier("B") == Tier::B);
  CHECK(parseTier("tier c") == Tier::C);
  CHECK_FALSE(parseTier("hardware"));  // the old names are only read from an old tier.txt
  CHECK_FALSE(parseTier("d"));
  CHECK_FALSE(parseTier("tier"));
}

TEST_CASE("the ceiling comes from the device") {
  CHECK(tierCeiling(phone()) == Tier::B);
  CHECK(tierCeiling(rtx()) == Tier::A);

  DeviceCaps old = phone();
  old.apiVersion = VK_MAKE_API_VERSION(0, 1, 0, 61);
  CHECK_FALSE(tierCeiling(old));
  CHECK(mentions(missingFor(Tier::C, old), "Vulkan 1.1"));

  DeviceCaps noQueue = phone();
  noQueue.queueFamily = -1;
  CHECK_FALSE(tierCeiling(noQueue));

  // A phone that gains ray queries gets Tier A: no platform cap.
  DeviceCaps newPhone = phone();
  newPhone.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
  newPhone.accelerationStructure = newPhone.rayQuery = newPhone.bufferDeviceAddress = true;
  newPhone.deferredHostOperations = true;
  CHECK(tierCeiling(newPhone) == Tier::A);

  DeviceCaps noRayQuery = rtx();
  noRayQuery.rayQuery = false;
  CHECK(tierCeiling(noRayQuery) == Tier::B);
  CHECK(missingFor(Tier::A, noRayQuery) == std::vector<std::string>{"ray queries"});
}

TEST_CASE("the first launch is Tier C") {
  TierInputs in;
  in.ceiling = Tier::A;
  const TierChoice c = chooseTier(in);
  CHECK(c.tier == Tier::C);
  CHECK(c.save == Tier::C);
}

TEST_CASE("the saved choice is used, held to the ceiling but kept") {
  TierInputs in;
  in.ceiling = Tier::A;
  in.saved = Tier::A;
  CHECK(chooseTier(in).tier == Tier::A);

  in.ceiling = Tier::B;  // another GPU, or a driver lost a feature
  const TierChoice c = chooseTier(in);
  CHECK(c.tier == Tier::B);
  CHECK(c.save == Tier::A);
}

TEST_CASE("a crash drops to Tier C and forgets the choice") {
  TierInputs in;
  in.ceiling = Tier::A;
  in.saved = Tier::A;
  in.lastRunCrashed = true;
  const TierChoice c = chooseTier(in);
  CHECK(c.tier == Tier::C);
  CHECK(c.save == Tier::C);
}

TEST_CASE("--tier is this run only") {
  TierInputs in;
  in.ceiling = Tier::B;
  in.saved = Tier::B;
  in.override = Tier::C;
  TierChoice c = chooseTier(in);
  CHECK(c.tier == Tier::C);
  CHECK(c.save == Tier::B);

  in.override = Tier::A;  // above the ceiling
  c = chooseTier(in);
  CHECK(c.tier == Tier::B);
}

TEST_CASE("the device pick: discrete first, then tier, presenting when asked") {
  DeviceCaps integratedRt = rtx();
  integratedRt.name = "an integrated GPU with ray queries";
  integratedRt.discrete = false;
  DeviceCaps discreteNoRt = phone();
  discreteNoRt.discrete = true;
  CHECK(pickDevice({integratedRt, discreteNoRt}, true) == size_t{1});
  CHECK(pickDevice({phone(), rtx()}, true) == size_t{1});

  DeviceCaps headless = rtx();
  headless.present = false;
  CHECK(pickDevice({phone(), headless}, true) == size_t{0});
  CHECK(pickDevice({phone(), headless}, false) == size_t{1});

  DeviceCaps old = phone();
  old.apiVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
  CHECK_FALSE(pickDevice({old}, true));
  CHECK_FALSE(pickDevice({}, false));
}

TEST_CASE("the capabilities record is JSON with the device's words escaped") {
  DeviceCaps c = rtx();
  c.driverInfo = "build \"566\"\\x";
  c.extensions = {"VK_KHR_ray_query", "VK_KHR_swapchain"};
  const std::string j = c.toJson();
  CHECK(j.find("\"name\": \"NVIDIA GeForce RTX 5060 Ti\"") != std::string::npos);
  CHECK(j.find("\"driverInfo\": \"build \\\"566\\\"\\\\x\"") != std::string::npos);
  CHECK(j.find("\"rayQuery\": true") != std::string::npos);
  CHECK(j.find("\"apiVersion\": \"1.4.312\"") != std::string::npos);
  CHECK(c.hasExtension("VK_KHR_swapchain"));
  CHECK_FALSE(c.hasExtension("VK_KHR_dynamic_rendering"));
}
