
void get_bucket_state(std::vector<Ball> &&dis_coords)
{
    std::vector<int> ball_in_buckets[5];
    int i = 0;
    for(auto &ball:dis_coords)
    {
        i ++;
        for(int j = 0; j < 5; j ++)
            if( std::sqrt(
                    std::pow(Field.bucket_coord[j][0] - ball.xyz[0], 2)+
                    std::pow(Field.bucket_coord[j][1] - ball.xyz[1], 2)+
                    std::pow(Field.bucket_coord[j][2] - ball.xyz[2], 2)
                ) < BucketRadius)
            {
                ball_in_buckets[j].push_back(i);
                break;
            }
    }
    for(int j = 0; j < 5; j ++)
    {
        std::sort(
            ball_in_buckets[i].begin(),
            ball_in_buckets[i].end(), 
            [&dis_coords](int a, int b)->bool{
                return dis_coords[a].xyz[3] < dis_coords[b].xyz[3];
            }
            );
        
        for(int k = 0; j < 3; k ++)
            buckets_state[j][k] = dis_coords[ball_in_buckets[j][k]].class_id;
    }

}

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
    Python::pyModule pyModule;
    Python::pyFunc py_run;
    DecisionMaker(){
        printf("Starting to load Python...\n");
        Python py;
        PyRun_SimpleString("import sys");
        PyRun_SimpleString("sys.path.append('/home/rc/Projects/yolov8/yolov8/python/code')");
        pyModule = py.import("CInterface");
        printf("Python Loaded\n");
    }
    int make(std::string state){
        PyObject* pArgs = PyTuple_New(1);
        PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", state.c_str())); 
        PyObject* pReturn = PyObject_CallObject(py_run, pArgs);
        int nResult;
        PyArg_Parse(pReturn, "i", &nResult);
        return nResult;
    }
};