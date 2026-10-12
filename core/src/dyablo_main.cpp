#include "main/DyabloMain.h"

int main(int argc, char *argv[])
{
  using namespace dyablo;

  std::string main_name = "legacy";
  if( argc > 1 )
  {
    std::string arg1(argv[1]); 
    if(arg1.starts_with("--main="))
    {
      main_name = arg1.substr( arg1.find_first_of('=')+1, arg1.size() );
      // Clear --main= option
      argc--;
      argv[1] = argv[0];
      argv++;
    }    
  }

  std::cout << R"(
 ___               _     _       
|  _ \ _   _  __ _| |__ | | ___  
| | | | | | |/ _` | '_ \| |/ _ \    
| |_| | |_| | (_| | |_) | | (_) | _->
|____/ \__, |\__,_|_.__/|_|\___/_/
       |___/ 

)";
  std::cout << "       Main : " << main_name << std::endl;
  std::unique_ptr<DyabloMain> dyablo_main = DyabloMainFactory::make_instance(main_name);

  return dyablo_main->main(argc, argv);

} // end main
