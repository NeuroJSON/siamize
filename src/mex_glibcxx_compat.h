/***************************************************************************
**  \file    mex_glibcxx_compat.h
**  \brief   Keep the Linux MEX loadable in MATLAB: no GLIBCXX_3.4.30 references
**
**  A MEX runs on MATLAB's own libstdc++.so.6 (R2024a: GLIBCXX <= 3.4.28).
**  GCC 12's libstdc++ gave std::condition_variable::wait(unique_lock<mutex>&)
**  a new default version, GLIBCXX_3.4.30, so a MEX linked against it cannot
**  load in MATLAB, whichever GCC compiled it. CMake force-includes this header
**  (-include) into every source of the Linux MEX builds, binding the call to
**  the original GLIBCXX_3.4.11 version, which every libstdc++ since GCC 4.4 has.
***************************************************************************/

#ifndef SIAMIZE_MEX_GLIBCXX_COMPAT_H
#define SIAMIZE_MEX_GLIBCXX_COMPAT_H

#if defined(__cplusplus) && defined(__linux__)
__asm__(".symver _ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE,"
        "_ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE@GLIBCXX_3.4.11");
#endif

#endif
