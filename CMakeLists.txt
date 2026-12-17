cmake_minimum_required(VERSION 3.10)
project(fast_lio)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(catkin REQUIRED COMPONENTS geometry_msgs nav_msgs sensor_msgs roscpp
  std_msgs pcl_ros tf visualization_msgs eigen_conversions message_generation)
find_package(OpenMP REQUIRED)
find_package(PythonLibs 3 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL 1.8 REQUIRED)
add_message_files(FILES Pose6D.msg)
generate_messages(DEPENDENCIES geometry_msgs)
catkin_package(CATKIN_DEPENDS message_runtime)
include_directories(include ${PYTHON_INCLUDE_DIRS} ${catkin_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS})
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/Log" "${PROJECT_BINARY_DIR}/PCD")
add_executable(fastlio_mapping src/laserMapping.cpp src/preprocess.cpp
  src/ObservabilityAnalyzer.cpp src/Phase2E6Diagnostics.cpp include/ikd-Tree/ikd_Tree.cpp)
target_compile_definitions(fastlio_mapping PRIVATE ROOT_DIR="${PROJECT_BINARY_DIR}/" MP_EN MP_PROC_NUM=3)
target_compile_options(fastlio_mapping PRIVATE -O3)
add_dependencies(fastlio_mapping ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fastlio_mapping ${catkin_LIBRARIES} ${PCL_LIBRARIES} OpenMP::OpenMP_CXX ${PYTHON_LIBRARIES} glog)
add_executable(mpaw_scan_scores tools/scan_scores.cpp src/preprocess.cpp)
target_compile_options(mpaw_scan_scores PRIVATE -O3)
target_link_libraries(mpaw_scan_scores ${catkin_LIBRARIES} ${PCL_LIBRARIES})
if(CATKIN_ENABLE_TESTING)
  foreach(test_name mpaw_evidence ouster_ring adaptive_schur_budget shared_measurement_selection)
    add_executable(test_${test_name} tests/${test_name}.cpp)
    target_compile_options(test_${test_name} PRIVATE -UNDEBUG)
    target_link_libraries(test_${test_name} ${PCL_LIBRARIES})
    add_test(NAME ${test_name} COMMAND test_${test_name})
  endforeach()
  add_test(NAME evaluate_trajectory
    COMMAND ${PYTHON_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p test_evaluate_trajectory.py)
  add_test(NAME evaluate_reflection_scores
    COMMAND ${PYTHON_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p test_evaluate_reflection_scores.py)
  add_test(NAME replay_ablation
    COMMAND ${PYTHON_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p test_replay_ablation.py)
endif()
