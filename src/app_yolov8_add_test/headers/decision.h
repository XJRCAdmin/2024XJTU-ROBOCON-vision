
#include "Python.h"

// python 
// https://zhuanlan.zhihu.com/p/450318119
// https://docs.python.org/3/c-api/object.html
class Python{
public:
	Python(){
		Py_Initialize();
		if(Py_IsInitialized() == 0)
		{
			printf("Python init failed");
			exit(1);
		}
	}
	~Python(){
		Py_Finalize();
	}
	using pyModule = PyObject *;
	pyModule import(const char *module)
	{
		pyModule pModule = PyImport_ImportModule(module); // main.py
		if(pModule == nullptr){
			printf("Python Module %s not found", module);
			exit(1);
		}
		return pModule;
	}
	using pyFunc = PyObject *;
	pyFunc getAttrFunc(pyModule pModule, const char *funcName){
		pyFunc pFunc = PyObject_GetAttrString(pModule, funcName);
		if(pFunc == nullptr || PyCallable_Check(pFunc) == 0){
			printf("Python Function %s not found", funcName);
			exit(1);
		}
		return pFunc;
	}
};

class DecisionMaker{
	Python py;
    Python::pyModule pyModule;
    Python::pyFunc py_run;
public:
    DecisionMaker(){
        printf("Starting to load Python...\n");
        PyRun_SimpleString("import sys");
        PyRun_SimpleString("sys.path.append('/home/rc/Projects/yolov8/yolov8/python/code')");
        pyModule = py.import("CInterface");
		py_run = py.getAttrFunc(pyModule, "run");
        printf("Python Loaded\n");
    }
    int decide(std::string state){
        PyObject* pArgs = PyTuple_New(1);
        PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", state.c_str())); 
        PyObject* pReturn = PyObject_CallObject(py_run, pArgs);
		if(pReturn == nullptr)
		{
			PyErr_Print();
            fprintf(stderr,"Call failed\n");
			return -1;
		}
        int nResult;
        PyArg_Parse(pReturn, "i", &nResult);
        return nResult;
    }
};