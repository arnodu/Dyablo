#pragma once

#include "DyabloMain_base.h" // IWYU pragma: export

template<>
inline bool dyablo::DyabloMainFactory::init()
{
  return true;
}