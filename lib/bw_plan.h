#pragma once
#include "baxterwu_lib.h"
#include <string>

// Scratch is local to one invocation. No packed representation survives a call.
class BwPlan {
public:
    BwPlan(Params params, const std::string& mode, bool scheduled = false);
    ~BwPlan();
    BwPlan(const BwPlan&) = delete;
    BwPlan& operator=(const BwPlan&) = delete;
    int group() const { return group_; }
    const char* reason() const { return reason_; }
    void run(void* states, mainMemoryPointers device, Params params, int boundary) const;
private:
    int sites_, replicas_;
    int group_ = 0;
    unsigned* bits_ = nullptr;
    const char* reason_ = "explicit";
};
