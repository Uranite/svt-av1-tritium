/*
* Copyright(c) 2019 Intel Corporation
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/
#ifndef EbObject_h
#define EbObject_h
#include <stdlib.h>
#include <string.h>

#include "EbSvtAv1Enc.h"
#include "svt_malloc.h"

/*typical usage like this.

  typedef A {
      EbDctor dctor;
      //...
  };

  a_dctor(void* p)
  {
      A* a = (A*)p;
      //free everything allocated by A;
  }

  a_ctor(A* a)
  {
      //this not need if you do not need a deconsturctor.
      a->dctor = a_dctor;
      //consturct everything
  }

  A* o;
  EB_NEW(o, a_ctor);
  //...
  EB_RELEASE(o);

}
*/

typedef void (*EbDctor)(void* pobj);

#define EB_DELETE_UNCHECKED(pobj)                     \
    do {                                              \
        if ((pobj)->dctor)                            \
            (pobj)->dctor(pobj);                      \
        EB_REMOVE_MEM_ENTRY((void*)(pobj), EB_C_PTR); \
        svt_aom_free((void*)(pobj));                  \
        (pobj) = NULL;                                \
    } while (0)

//trick: to support zero param constructor
#define EB_VA_ARGS(...) , ##__VA_ARGS__

#define EB_NO_THROW_CALLOC_OBJ(pobj, size)              \
    do {                                                \
        void* eb_obj = svt_aom_memalign(ALVALUE, size); \
        if (eb_obj)                                     \
            memset(eb_obj, 0, size);                    \
        (pobj) = eb_obj;                                \
        EB_NO_THROW_ADD_MEM((pobj), (size), EB_C_PTR);  \
    } while (0)

#define EB_NO_THROW_NEW(pobj, ctor, ...)              \
    do {                                              \
        EbErrorType err;                              \
        size_t      size = sizeof(*pobj);             \
        EB_NO_THROW_CALLOC_OBJ(pobj, size);           \
        if (pobj) {                                   \
            err = ctor(pobj EB_VA_ARGS(__VA_ARGS__)); \
            if (err != EB_ErrorNone)                  \
                EB_DELETE_UNCHECKED(pobj);            \
        }                                             \
    } while (0)

#define EB_NEW(pobj, ctor, ...)                   \
    do {                                          \
        EbErrorType err;                          \
        size_t      size = sizeof(*pobj);         \
        EB_NO_THROW_CALLOC_OBJ(pobj, size);       \
        EB_CHECK_MEM(pobj);                       \
        err = ctor(pobj EB_VA_ARGS(__VA_ARGS__)); \
        if (err != EB_ErrorNone) {                \
            EB_DELETE_UNCHECKED(pobj);            \
            return err;                           \
        }                                         \
    } while (0)

#define EB_DELETE(pobj)                \
    do {                               \
        if (pobj)                      \
            EB_DELETE_UNCHECKED(pobj); \
    } while (0)

#define EB_DELETE_PTR_ARRAY(pa, count)    \
    do {                                  \
        uint32_t i;                       \
        if (pa) {                         \
            for (i = 0; i < count; i++) { \
                EB_DELETE(pa[i]);         \
            }                             \
            EB_FREE(pa);                  \
        }                                 \
    } while (0)

#undef EB_DELETE_UNCHECK //do not use this outside
//#undef EB_VA_ARGS

#endif //EbObject_h
