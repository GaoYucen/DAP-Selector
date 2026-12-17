CXX      := c++
CXXFLAGS := -std=c++17 -O3 -shared -fPIC
UNAME_S  := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  EXT := dylib
else
  EXT := so
endif

all: cpp/batch.$(EXT) cpp/audit.$(EXT) cpp/finalaudit.$(EXT)

cpp/batch.$(EXT): cpp/algo.cpp cpp/scale.cpp cpp/batch.inc cpp/event.inc cpp/joint.inc cpp/safe.inc
	$(CXX) $(CXXFLAGS) -ffp-contract=off cpp/algo.cpp -o $@

cpp/audit.$(EXT): cpp/audit.cpp
	$(CXX) $(CXXFLAGS) cpp/audit.cpp -o $@

cpp/finalaudit.$(EXT): cpp/last.cpp
	$(CXX) $(CXXFLAGS) cpp/last.cpp -o $@

clean:
	rm -f cpp/*.dylib cpp/*.so *.dylib *.so

.PHONY: all clean
