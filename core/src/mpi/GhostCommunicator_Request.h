#pragma once

#include <functional>
#include <utility>
#include <iostream>

namespace dyablo {

/**
 * @brief Pending ghost communication, returned by GhostCommunicator methods
 *
 * - wait() completes the communication
 * - The destructor calls wait() : a request that is not stored completes immediately
 **/
class GhostCommunicator_Request
{
private:
  std::function<void()> on_complete;

public:
  /// Request with nothing left to do (e.g. for blocking implementations)
  GhostCommunicator_Request() = default;

  /// Request that calls on_complete() in wait()
  explicit GhostCommunicator_Request( std::function<void()> on_complete )
  : on_complete( std::move(on_complete) )
  {}

  GhostCommunicator_Request( const GhostCommunicator_Request& ) = delete;
  GhostCommunicator_Request& operator=( const GhostCommunicator_Request& ) = delete;
  GhostCommunicator_Request& operator=( GhostCommunicator_Request&& o ) = delete;

  GhostCommunicator_Request( GhostCommunicator_Request&& o ) noexcept
  : on_complete( o.on_complete )
  {
    o.on_complete = nullptr; // Would be undefined value otherwise
  }

  ~GhostCommunicator_Request()
  {
    this->wait();
  }

  /// Complete the communication. Does nothing if already completed
  void wait()
  {
    auto f = std::move( on_complete );
    on_complete = nullptr; // Reset before : f() might throw in destructor
    if( f )
      f();
  }
};

} // namespace dyablo
