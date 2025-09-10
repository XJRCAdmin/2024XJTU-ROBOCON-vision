cmake_path=../tools/cmake-3.28.0-rc2-linux-x86_64/bin/cmake

function cmake_ver(){
    output="$(cmake --version | head -1)"
    echo "${output}" | grep -o '[0-9][\.][0-9]*'
    version="$(echo "${output}" | grep -o '[0-9][\.][0-9]*')"
    echo "$version"
    cmakeOk=1
    if [ ! $version ];then
        cmakeOk=0
    else	
        num=3.25
        if [ `expr $version \>= $num` -ne 0 ];then
            echo "cmake is >= $num"
        else
            echo "cmake is < $num"
            cmakeOk=0
        fi
    fi
    return $cmakeOk
}

# $1:src $2:dst/build
function cpmk(){
    allargs=($@)
    args=()
    for (( i = 2; i <= $#; i ++ )); do 
        args+=(${allargs[$i]})
    done
    echo ${args[@]}
    mkdir $2/build
    sudo ${cmake_path} \
    -D CMAKE_BUILD_TYPE=Release   \
    -S $1 \
    -B $2/build && \
    ${args[@]} \
    sudo ${cmake_path} --build $2/build --parallel $(nproc)
    #&& sudo cmake --install $2/build
    sudo chmod 777 -R $2/build
    echo "CMAKE BUILD INSTALL FINISHED"
}

flag_file=flag_.cfg
curent_path=$(pwd)
bashsource=bashcmd.sh
ins_dir=$curent_path/installs
src_dir=$curent_path/packages

if [[ ! -f $flag_file ]];then
    echo "1" >> $flag_file
else
    echo "source $current_path/$bashsource" >> ~/.bashrc
fi

function cmake_ins(){
    echo "Stage.Start: checking and upgrading cmake"
    cmake_n=cmake-3.28.0-rc2-linux-x86_64
        if [[ $(cmake_ver) == 0 ]];then
            sudo apt remove cmake
            if [[ ! -d $ins_dir/$cmake_n ]]; then
                echo "cmake doesn't exsist"
                echo "download cmake-3.28.0-rc2 from https://cmake.org/files/v3.20/$cmake_n.tar.gz"
                sudo curl -L https://cmake.org/files/v3.20/$cmake_n.tar.gz --output $src_dir/$cmake_n.tar.gz
                sudo tar -xvf $src_dir/$cmake_n.tar.gz -C $src_dir
                sudo mv -r $src_dir/$cmake_n $ins_dir/$cmake_n
            fi
            echo "cmake exsists, adding to path"
            echo "PATH=$ins_dir/$cmake_n/bin:$PATH" >> $bashsource
        else
            echo "the cmake is qualified"
        fi
    echo "Stage.End: checking and upgrading cmake"
} 

function eigen_ins(){
    echo "Stage.Start: install eigen"
        if [[ ! -d $src_dir/eigen]]; then
            echo "eigen doesn't exsist; git from https://github.com/eigenteam/eigen-git-mirror"
            git clone https://github.com/eigenteam/eigen-git-mirror $src_dir/eigen
        fi
        echo "eigen exist in source; start to cmake"
        cpmk $src_dir/eigen $ins_dir/eigen
        sudo cp -r /usr/local/include/eigen3/Eigen /usr/local/include
    echo "Stage.End: install eigen"
}


# choose a new version
# https://github.com/opencv/opencv/releases
function opencv4.8.0_ins(){
    echo "Stage.Start: install opencv-4.8.0"
    if [[ ! -d $src_dir/opencv-4.8.0 ]]; then
        echo "sources doesn't included; download from https://github.com/opencv/opencv/archive/4.8.0.zip"
        sudo curl -L https://github.com/opencv/opencv/archive/4.8.0.zip --output $src_dir/opencv-4.8.0.zip
        sudo unzip $src_dir/opencv-4.8.0.zip -d $src_dir/opencv-4.8.0
        echo "sources doesn't included; download from https://github.com/opencv/opencv_contrib/archive/refs/tags/4.8.0.tar.gz"
        sudo curl -L https://github.com/opencv/opencv_contrib/archive/refs/tags/4.8.0.tar.gz --output $src_dir/opencv-4.8.0_contrib.tar.gz
        sudo tar -xvf $src_dir/opencv-4.8.0_contrib.tar.gz -C $src_dir/opencv-4.8.0_contrib
        sudo cp -r $src_dir/opencv-4.8.0_contrib/modules/videostab $src_dir/opencv-4.8.0/modules
    fi
    cpmk $src_dir/opencv-4.8.0 $ins_dir/opencv-4.8.0
    echo "source $ins_dir/opencv-4.8.0/setup_vars.sh" >> $bashsource 
    echo "Stage.End: install opencv-4.8.0"
}

# choose a new version
# https://github.com/IntelRealSense/librealsense/releases
function librealsense_ins(){
    echo "Stage.Start: install realsenseSDKv2.54.1"
    if [[ ! -d $src_dir/realsenseSDKv2.54.1 ]]; then
        echo "sources doesn't included; download from https://github.com/IntelRealSense/librealsense/archive/refs/tags/v2.54.1.tar.gz"
        sudo curl -L https://github.com/IntelRealSense/librealsense/archive/refs/tags/v2.54.1.tar.gz --output $src_dir/realsenseSDKv2.54.1.tar.gz
        sudo tar -xvf $src_dir/realsenseSDKv2.54.1.tar.gz -C $src_dir/realsenseSDKv2.54.1
        sudo curl -L https://github.com/curl/curl/archive/refs/tags/curl-7_75_0.zip --output $src_dir/realsenseSDKv2.54.1/third-party/curl-7_75_0.zip
        sudo cp ./external_libcurl.cmake $src_dir/realsenseSDKv2.54.1/CMake/external_libcurl.cmake
    fi
    cpmk $src_dir/realsenseSDKv2.54.1 $ins_dir/realsenseSDKv2.54.1
    echo "Stage.End: install realsenseSDKv2.54.1 "
}
packs=('cmake' 'eigen' 'openvino' 'opencv4.8.0' 'librealsense')

while true; do
    echo "" && echo "Tpye in orders;entering in anything else will trigger a full download"
    select pk in ${packs[@]}; do
        case $pk in 'cmake')
            cmake_ins
        ;;'eigen')
            eigen_ins
        ;;'opencv4.8.0')
            opencv4.8.0_ins
        ;;'librealsense')
            librealsense_ins
        ;;*)
            echo "all packs $packs will be installed"
            cmake_ins
            eigen_ins
            opencv4.8.0_ins
            librealsense_ins
            break;
        ;;
        esac
    done
done

# sudo cmake \
# -D CMAKE_BUILD_TYPE=RELEASE \
# -D OPENCV_EXTRA_MODULES_PATH=/home/pyh/下载/opencv-4.8.0/opencv_contrib-4.8.0/modules   \
# -S /home/pyh/下载/opencv-4.8.0 \
# -B /home/pyh/intel/opencv && \
# sudo cmake --build /home/pyh/intel/opencv --parallel $(nproc) &&
# sudo cmake --install /home/pyh/intel/opencv


# 更新源
# apt apt-fast 替换 apt-get
# apt-get build_essential gcc
# mkdir yolov8
cd yolov8
mkdir 3rdparty
mkdir bin
mkdir tools
# install cmake to tools 
# export cmake directory

# install 
