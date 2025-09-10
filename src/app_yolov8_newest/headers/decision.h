#include "Python.h"

/// @brief Python类，用于初始化Python环境并执行Python代码
/// @refitem https://zhuanlan.zhihu.com/p/450318119
/// @refitem https://docs.python.org/3/c-api/object.html
class Python{
public:
	/// @brief 构造函数，用于初始化Python解释器
	Python(){
		Py_Initialize(); // 初始化Python解释器
		if(Py_IsInitialized() == 0)
		{
			printf("Python init failed");
			exit(1); // 若初始化Python失败，退出程序
		}
	}

	/// @brief 析构函数，释放Python解释器
	~Python(){
		Py_Finalize(); // 释放Python解释器
	}

	// 定义类型别名，用于表示Python对象
	using pyModule = PyObject *;

	/// @brief 导入Python模块
	/// @param module 要导入的模块名
	/// @return 导入的Python模块对象
	pyModule import(const char *module)
	{
		pyModule pModule = PyImport_ImportModule(module); // 导入指定的Python模块，本项目指main.py
		if(pModule == nullptr){
			printf("Python Module %s not found", module);
			exit(1); // 若导入失败，退出程序
		}
		return pModule;
	}

	// 定义类型别名，用于表示Python函数
	using pyFunc = PyObject *;

	/// @brief 从模块中获取指定的Python函数
	/// @param pModule Python模块对象
	/// @param funcName 要获取的函数名
	/// @return 获取的Python函数对象
	pyFunc getAttrFunc(pyModule pModule, const char *funcName){
		pyFunc pFunc = PyObject_GetAttrString(pModule, funcName); // 从模块中获取对象
		if(pFunc == nullptr || PyCallable_Check(pFunc) == 0){
			printf("Python Function %s not found", funcName);
			exit(1); //若函数获取失败或不可调用，退出程序
		}
		return pFunc;
	}
};


/// @brief DecisionMaker类用于调用Python脚本执行决策
class DecisionMaker{
	Python py;					// Python类对象，用于Python操作
    Python::pyModule pyModule;	// Python模块对象
    Python::pyFunc py_run;		// Python函数对象
public:
	/// @brief 构造函数，加载Python模块和函数
    DecisionMaker(){
        printf("Starting to load Python...\n");
        PyRun_SimpleString("import sys");
		// 设置Python搜索路径
        PyRun_SimpleString("sys.path.append('/home/rc/Projects/yolov8/yolov8/python/code')");
        pyModule = py.import("CInterface"); // 导入指定的Python模块
		py_run = py.getAttrFunc(pyModule, "run"); // 获取模块中的指定函数
        printf("Python Loaded\n");
    }
	
	/// @brief 使用Python函数进行决策
	/// @param state 输入的状态字符串
	/// @return Python函数返回的结果 
    int decide(std::string state){
		// 创建参数元祖并设置参数
        PyObject* pArgs = PyTuple_New(1);
        PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", state.c_str())); 

		// 调用Python函数并获取返回值
        PyObject* pReturn = PyObject_CallObject(py_run, pArgs);
		if(pReturn == nullptr)
		{
			PyErr_Print(); // 打印错误信息
            fprintf(stderr,"Call failed\n");
			return -1;	// 调用失败，返回-1
		}
        int nResult;
		// 解析Python函数的返回值
        PyArg_Parse(pReturn, "i", &nResult);
        return nResult;	// 返回决策结果
    }
};