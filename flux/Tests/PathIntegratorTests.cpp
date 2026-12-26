#include <gtest/gtest.h>

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/Context.h"

TEST(PathIntegratorTests, ActivatesOnlyTheIntegratorTheHostSets) {
    auto context = flux::Context::create();

    EXPECT_FALSE(context->getActiveIntegrator());
    auto first = context->create<flux::PathIntegrator>(kira::Properties{});
    EXPECT_FALSE(context->getActiveIntegrator());
    EXPECT_FALSE(first->usesShaderReorder());

    context->setActiveIntegrator(first);
    EXPECT_EQ(context->getActiveIntegrator().get(), first.get());
}

TEST(PathIntegratorTests, ReadsShaderReorderingAndChunkSizeFromProperties) {
    auto context = flux::Context::create();
    kira::Properties props;
    props.set("shader_reorder", true);
    props.set("chunk_size", std::uint32_t{32});

    auto integrator = context->create<flux::PathIntegrator>(props);

    EXPECT_TRUE(integrator->usesShaderReorder());
    EXPECT_EQ(integrator->getChunkSize(), 32U);

    props.set("chunk_size", std::uint32_t{0});
    EXPECT_EQ(context->create<flux::PathIntegrator>(props)->getChunkSize(), 1U);
}
