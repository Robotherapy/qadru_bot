cmake_minimum_required(VERSION 3.8)
project(qadru_bot)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS scripts/cmd_vel_gait scripts/sensor_visualizer DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config description launch worlds meshes DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(gait test/test_gait.py)
  ament_add_pytest_test(description test/test_description.py)
  ament_add_pytest_test(ros_controls test/test_ros_controls.py)
endif()

ament_package()
