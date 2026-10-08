#pragma once

#include <csignal>
#include <iostream>

class InterruptHandler
{
private:
 int sig;
public:
  InterruptHandler(int sig) 
  : sig(sig)
  { 
    signal(sig, handler); 
  };

  ~InterruptHandler()
  {
    signal( sig, SIG_DFL );
  }

  static bool& interrupted()
  {
    static bool res = false;
    return res;
  }

  static void handler(int sig)
  {
    if (!interrupted())
    {
      std::cout << "Signal " << sig << " : ending simulation..." << std::endl;
      interrupted() = true;
    }
    else
    {
      std::cout << "Signal " << sig << " : killing simulation!" << std::endl;
      raise(SIGABRT);
    }
  };
};