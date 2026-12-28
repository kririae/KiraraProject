#include <gtest/gtest.h>

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/Context.h"
#include "flux/Shading/EDF.h"

TEST(PathIntegratorTests, ActivatesOnlyTheIntegratorTheHostSets) {
    auto context = flux::Context::create();

    EXPECT_FALSE(context->getActiveIntegrator());
    auto first = context->create<flux::PathIntegrator>(kira::Properties{});
    EXPECT_FALSE(context->getActiveIntegrator());
    EXPECT_FALSE(first->usesShaderReorder());

    context->setActiveIntegrator(first);
    EXPECT_EQ(context->getActiveIntegrator().get(), first.get());
}

TEST(PathIntegratorTests, ReadsShaderReorderingFromProperties) {
    auto context = flux::Context::create();
    kira::Properties props;
    props.set("shader_reorder", true);

    auto integrator = context->create<flux::PathIntegrator>(props);

    EXPECT_TRUE(integrator->usesShaderReorder());
}
