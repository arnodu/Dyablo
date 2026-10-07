#pragma once

#include "utils/misc/RegisteringFactory.h"

namespace dyablo {

class DyabloMain{
public:
    //DyabloMain_base();
    virtual ~DyabloMain(){};
    virtual int main( int argc, char* argv[] ) = 0;
};

using DyabloMainFactory = RegisteringFactory<DyabloMain>;

} //namespace dyablo 