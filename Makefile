CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -Wno-maybe-uninitialized
EIGEN_INC = -I/usr/include/eigen3

TARGET = hf_solver
SRCS = main.cpp integrals.cpp geminals.cpp geminals_extra.cpp h2o_solver.cpp gradients.cpp
OBJS = $(SRCS:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $(TARGET)

%.o: %.cpp integrals.hpp geminals.hpp
	$(CXX) $(CXXFLAGS) $(EIGEN_INC) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean

