@echo off
rem ==============================================================================
rem build.bat - Build helper script for the Cognitive tensor library (Windows)
rem
rem The same as build.sh, for cmd.exe. It is a thin wrapper around CMake:
rem   1. Parses user-friendly command-line options (build type, generator,
rem      dependencies, targets).
rem   2. Validates the requested dependencies against the supported list.
rem   3. Translates the options into the matching CMake definitions, e.g.
rem        --use-dependency blas   becomes -DCOGNITIVE_USE_BLAS=ON
rem        --try-install eigen     becomes -DCOGNITIVE_TRY_INSTALL_EIGEN=ON
rem        --force-install spdlog  becomes -DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON
rem        --dependency-root "ffmpeg=C:\libs\ffmpeg" becomes -DCOGNITIVE_FFMPEG_ROOT=C:/libs/ffmpeg
rem   4. Configures the project with CMake into a per-configuration build
rem      directory (build\Release or build\Debug).
rem   5. Builds the project (all targets, or only the ones requested).
rem      With --target none, step 5 is skipped (configure only).
rem
rem cmd.exe splits an unquoted argument at commas and equals signs. Lists written
rem as blas,lapack still work (the pieces are joined again), but a value with an
rem equals sign must be quoted: --dependency-root "ffmpeg=C:\libs\ffmpeg".
rem
rem Run "build.bat --help" for the full list of options.
rem ==============================================================================

setlocal EnableExtensions EnableDelayedExpansion

rem ==========================================
rem Default Configuration
rem ==========================================

rem Build configuration passed to CMake (Release unless --debug is given).
set "BUILD_TYPE=Release"

rem CMake generator, e.g. "Ninja" or "Visual Studio 17 2022".
rem Empty means "let CMake pick its default generator".
set "GENERATOR="

rem Comma-separated lists filled by the argument parser.
set "TRY_INSTALL="
set "FORCE_INSTALL="
set "USE_DEPENDENCY="
set "TARGETS="
set "ROOT_ARGS="
set "DEPENDENCY_DIR="
set "CONFIGURE_ONLY=0"
set "INSTALL=0"
set "PREFIX="

rem Prefixes of the CMake definitions used by Cognitive.
set "USE_PREFIX=COGNITIVE_USE"
set "TRY_PREFIX=COGNITIVE_TRY_INSTALL"
set "FORCE_PREFIX=COGNITIVE_FORCE_INSTALL"

rem Whitelists used to validate user input (space separated).
set "SUPPORTED_USE=blas lapack eigen onednn opencl vision learn wave"
set "SUPPORTED_INSTALL=all spdlog stb_image eigen blas lapack onednn ffmpeg sndfile"
set "SUPPORTED_FORCE=all spdlog stb_image eigen blas lapack onednn ffmpeg sndfile"
set "SUPPORTED_ROOT=spdlog stb_image eigen blas lapack onednn ffmpeg sndfile"

rem ==========================================
rem Argument Parser
rem ==========================================

rem Walks through every command-line argument and stores the result in the
rem configuration variables above. Unknown options abort the script.
:parse
if "%~1"=="" goto :parsed
set "ARG=%~1"

if /i "!ARG!"=="--release" (
    set "BUILD_TYPE=Release"
    shift
    goto :parse
)
if /i "!ARG!"=="--debug" (
    set "BUILD_TYPE=Debug"
    shift
    goto :parse
)
if /i "!ARG!"=="--install" (
    set "INSTALL=1"
    shift
    goto :parse
)
if /i "!ARG!"=="--prefix" (
    call :require_value "!ARG!" "%~2"
    if errorlevel 1 exit /b 1
    set "PREFIX=%~2"
    set "PREFIX=!PREFIX:\=/!"
    shift
    shift
    goto :parse
)
if /i "!ARG!"=="--help" goto :show_help
if /i "!ARG!"=="-h" goto :show_help

if /i "!ARG!"=="--generator" (
    call :require_value "!ARG!" "%~2"
    if errorlevel 1 exit /b 1
    set "GENERATOR=%~2"
    shift
    shift
    goto :parse
)
if /i "!ARG!"=="--dependency-dir" (
    call :require_value "!ARG!" "%~2"
    if errorlevel 1 exit /b 1
    set "DEPENDENCY_DIR=%~2"
    set "DEPENDENCY_DIR=!DEPENDENCY_DIR:\=/!"
    shift
    shift
    goto :parse
)

rem The options that take a list: the value goes to the variable named in LIST_VAR.
if /i "!ARG!"=="--use-dependency" (set "LIST_VAR=USE_DEPENDENCY" & goto :take_list)
if /i "!ARG!"=="--try-install"    (set "LIST_VAR=TRY_INSTALL"    & goto :take_list)
if /i "!ARG!"=="--force-install"  (set "LIST_VAR=FORCE_INSTALL"  & goto :take_list)
if /i "!ARG!"=="--target"         (set "LIST_VAR=TARGET_LIST"    & goto :take_list)
if /i "!ARG!"=="--dependency-root" (set "LIST_VAR=ROOT_LIST"     & goto :take_list)
if /i "!ARG!"=="--sanitizer"      (set "LIST_VAR=SANITIZER_LIST" & goto :take_list)

echo Unknown argument: %~1
echo Use --help to see available options.
exit /b 1

rem A list value, e.g. blas,lapack. cmd.exe may have cut it at the commas into
rem several arguments: every following argument that is not an option is joined back.
:take_list
call :require_value "!ARG!" "%~2"
if errorlevel 1 exit /b 1
set "VALUE=%~2"
shift
shift
:take_more
set "NEXT=%~1"
if "!NEXT!"=="" goto :list_done
if "!NEXT:~0,2!"=="--" goto :list_done
set "VALUE=!VALUE!,!NEXT!"
shift
goto :take_more
:list_done
set "!LIST_VAR!=!VALUE!"
if "!LIST_VAR!"=="TARGET_LIST" call :store_targets
if "!LIST_VAR!"=="ROOT_LIST" (
    call :store_roots
    if errorlevel 1 exit /b 1
)
goto :parse

:parsed

rem ==========================================
rem Validation
rem ==========================================

rem Reject any dependency that is not in the supported lists, so typos fail
rem early instead of being silently ignored by CMake.
if defined USE_DEPENDENCY (
    for %%D in ("!USE_DEPENDENCY:,=" "!") do (
        call :require_supported "--use-dependency" "%%~D" "!SUPPORTED_USE!"
        if errorlevel 1 exit /b 1
    )
)
if defined TRY_INSTALL (
    for %%D in ("!TRY_INSTALL:,=" "!") do (
        call :require_supported "--try-install" "%%~D" "!SUPPORTED_INSTALL!"
        if errorlevel 1 exit /b 1
    )
)
if defined FORCE_INSTALL (
    for %%D in ("!FORCE_INSTALL:,=" "!") do (
        call :require_supported "--force-install" "%%~D" "!SUPPORTED_FORCE!"
        if errorlevel 1 exit /b 1
    )
)
if defined SANITIZER_LIST (
    for %%D in ("!SANITIZER_LIST:,=" "!") do (
        call :require_supported "--sanitizer" "%%~D" "address thread undefined"
        if errorlevel 1 exit /b 1
    )
)

rem ==========================================
rem Compose CMake Arguments
rem ==========================================

rem The script directory is treated as the project root, and each build type
rem gets its own folder (build\Release, build\Debug) so they never mix.
set "SCRIPT_DIR=%~dp0"
if "!SCRIPT_DIR:~-1!"=="\" set "SCRIPT_DIR=!SCRIPT_DIR:~0,-1!"
set "SCRIPT_DIR=!SCRIPT_DIR:\=/!"
set "SAN_SUFFIX="
if defined SANITIZER_LIST set "SAN_SUFFIX=-!SANITIZER_LIST:,=+!"
set "BUILD_DIR=!SCRIPT_DIR!/build/!BUILD_TYPE!!SAN_SUFFIX!"

rem --install: library only, in its own build directory.
if "!INSTALL!"=="1" (
    set "CONFLICT="
    if "!CONFIGURE_ONLY!"=="1" set "CONFLICT=1"
    if defined TARGETS set "CONFLICT=1"
    if defined SANITIZER_LIST set "CONFLICT=1"
    if defined CONFLICT (
        echo Error: --install cannot be combined with --target or --sanitizer.
        exit /b 1
    )
    set "BUILD_DIR=!BUILD_DIR!-install"
) else if defined PREFIX (
    echo Error: --prefix needs --install.
    exit /b 1
)

rem Base arguments: source dir, build dir, and build type.
set "CMAKE_ARGS=-S "!SCRIPT_DIR!" -B "!BUILD_DIR!" -DCMAKE_BUILD_TYPE=!BUILD_TYPE!"

if "!INSTALL!"=="1" (
    set "CMAKE_ARGS=!CMAKE_ARGS! -DCOGNITIVE_INSTALL=ON"
    for %%P in (TESTS EXAMPLES PLAYGROUND VISION_TESTS VISION_EXAMPLES LEARN_TESTS WAVE_TESTS WAVE_EXAMPLES) do (
        set "CMAKE_ARGS=!CMAKE_ARGS! -DCOGNITIVE_BUILD_%%P=OFF"
    )
    if defined PREFIX set "CMAKE_ARGS=!CMAKE_ARGS! -DCMAKE_INSTALL_PREFIX="!PREFIX!""
)

rem Only pass -G when the user picked a generator.
if defined GENERATOR set "CMAKE_ARGS=!CMAKE_ARGS! -G "!GENERATOR!""

rem --use-dependency becomes -DCOGNITIVE_USE_NAME=ON
rem Enables BLAS, LAPACK, Eigen, oneDNN, OpenCL, or the Vision, Learn or Wave module.
if defined USE_DEPENDENCY (
    for %%D in ("!USE_DEPENDENCY:,=" "!") do (
        call :to_upper "%%~D"
        set "CMAKE_ARGS=!CMAKE_ARGS! -D!USE_PREFIX!_!UPPER!=ON"
    )
)

rem --try-install becomes -DCOGNITIVE_TRY_INSTALL_NAME=ON ("all" gives ..._ALL)
rem Install the dependency with the package manager when it cannot be found.
if defined TRY_INSTALL (
    for %%D in ("!TRY_INSTALL:,=" "!") do (
        call :to_upper "%%~D"
        set "CMAKE_ARGS=!CMAKE_ARGS! -D!TRY_PREFIX!_!UPPER!=ON"
    )
)

rem --force-install becomes -DCOGNITIVE_FORCE_INSTALL_NAME=ON ("all" gives ..._ALL)
rem Clone and build the dependency from source when nothing else worked.
if defined FORCE_INSTALL (
    for %%D in ("!FORCE_INSTALL:,=" "!") do (
        call :to_upper "%%~D"
        set "CMAKE_ARGS=!CMAKE_ARGS! -D!FORCE_PREFIX!_!UPPER!=ON"
    )
)

rem --dependency-root name=path becomes -DCOGNITIVE_NAME_ROOT=path (collected by the parser)
set "CMAKE_ARGS=!CMAKE_ARGS!!ROOT_ARGS!"

rem --dependency-dir becomes -DCOGNITIVE_DEPENDENCY_DIR=path
if defined DEPENDENCY_DIR set "CMAKE_ARGS=!CMAKE_ARGS! -DCOGNITIVE_DEPENDENCY_DIR="!DEPENDENCY_DIR!""

rem --sanitizer becomes -DCOGNITIVE_SANITIZER=list (quoted: cmd.exe would split the commas)
if defined SANITIZER_LIST set "CMAKE_ARGS=!CMAKE_ARGS! "-DCOGNITIVE_SANITIZER=!SANITIZER_LIST!""

rem ==========================================
rem Configure
rem ==========================================

rem Print a summary of the chosen configuration before running CMake.
set "SHOW_GENERATOR=default"
if defined GENERATOR set "SHOW_GENERATOR=!GENERATOR!"
set "SHOW_USE=none"
if defined USE_DEPENDENCY set "SHOW_USE=!USE_DEPENDENCY:,= !"
set "SHOW_TRY=none"
if defined TRY_INSTALL set "SHOW_TRY=!TRY_INSTALL:,= !"
set "SHOW_FORCE=none"
if defined FORCE_INSTALL set "SHOW_FORCE=!FORCE_INSTALL:,= !"

echo ==^> Build type : !BUILD_TYPE!
echo ==^> Build dir  : !BUILD_DIR!
echo ==^> Generator  : !SHOW_GENERATOR!
echo ==^> Use        : !SHOW_USE!
echo ==^> Try install: !SHOW_TRY!
echo ==^> Force install: !SHOW_FORCE!
if "!CONFIGURE_ONLY!"=="1" (
    echo ==^> Targets    : none ^(configure only^)
) else if defined TARGETS (
    echo ==^> Targets    : !TARGETS!
) else (
    echo ==^> Targets    : all
)
echo(

rem Generate the build system (configure step).
cmake !CMAKE_ARGS!
if errorlevel 1 exit /b 1

rem ==========================================
rem Build
rem ==========================================

rem --target none: stop after configure.
if "!CONFIGURE_ONLY!"=="1" (
    echo(
    echo ==^> Configure finished ^(build skipped^): !BUILD_DIR!
    exit /b 0
)

rem Compile using all available cores; build only selected targets if given.
set "BUILD_ARGS=--build "!BUILD_DIR!" --config !BUILD_TYPE! --parallel"
if defined TARGETS set "BUILD_ARGS=!BUILD_ARGS! --target !TARGETS!"

cmake !BUILD_ARGS!
if errorlevel 1 exit /b 1

echo(
echo ==^> Build finished: !BUILD_DIR!

if "!INSTALL!"=="1" (
    cmake --install "!BUILD_DIR!" --config !BUILD_TYPE!
    if errorlevel 1 exit /b 1
)
exit /b 0

rem ==========================================
rem Helpers
rem ==========================================

rem Ensures an option that expects a value actually received one.
rem Called as: call :require_value "option" "value"
:require_value
set "CHECK=%~2"
if "!CHECK!"=="" (
    echo Error: %~1 requires a value.
    exit /b 1
)
if "!CHECK:~0,2!"=="--" (
    echo Error: %~1 requires a value.
    exit /b 1
)
exit /b 0

rem Fails when the value is not in the list of supported names.
rem Called as: call :require_supported "option" "value" "supported names"
:require_supported
set "FOUND=0"
for %%S in (%~3) do (
    if "%%S"=="%~2" set "FOUND=1"
)
if "!FOUND!"=="0" (
    echo Error: unsupported dependency for %~1: %~2
    echo Supported: %~3
    exit /b 1
)
exit /b 0

rem Converts a string to upper case (e.g. "blas" to "BLAS") into UPPER.
rem Used to build CMake definition names from user input.
:to_upper
set "UPPER=%~1"
for %%L in (A B C D E F G H I J K L M N O P Q R S T U V W X Y Z) do (
    set "UPPER=!UPPER:%%L=%%L!"
)
exit /b 0

rem "--target none" means: configure only, do not build. Otherwise the list
rem becomes the space separated target names that "cmake --build --target" takes.
:store_targets
if /i "!TARGET_LIST!"=="none" (
    set "TARGETS="
    set "CONFIGURE_ONLY=1"
) else (
    set "TARGETS=!TARGET_LIST:,= !"
)
exit /b 0

rem Splits "name=path,name=path" and turns every entry into a -D definition.
rem A path may hold spaces; backslashes become slashes so CMake takes the path as it is.
:store_roots
for %%E in ("!ROOT_LIST:,=" "!") do (
    set "ENTRY=%%~E"
    set "ROOT_NAME="
    set "ROOT_PATH="
    for /f "tokens=1* delims==" %%A in ("!ENTRY!") do (
        set "ROOT_NAME=%%A"
        set "ROOT_PATH=%%B"
    )
    if not defined ROOT_PATH (
        echo Error: --dependency-root expects name=path, got: !ENTRY!
        echo Put the value in double quotes: --dependency-root "ffmpeg=C:\libs\ffmpeg"
        exit /b 1
    )
    call :require_supported "--dependency-root" "!ROOT_NAME!" "!SUPPORTED_ROOT!"
    if errorlevel 1 exit /b 1
    call :to_upper "!ROOT_NAME!"
    set "ROOT_PATH=!ROOT_PATH:\=/!"
    set "ROOT_ARGS=!ROOT_ARGS! -DCOGNITIVE_!UPPER!_ROOT="!ROOT_PATH!""
)
exit /b 0

rem ==========================================
rem Help Message
rem ==========================================

rem Prints usage information for every supported option.
:show_help
echo Build Configuration Script (Cognitive) - Windows
echo ================================================
echo(
echo USAGE:
echo     build.bat [OPTIONS]
echo(
echo     A list written as a,b,c works. A value with an equals sign, or a
echo     generator name with spaces, must be in double quotes.
echo(
echo BUILD TYPE:
echo     --release
echo         Build using Release configuration (default).
echo(
echo     --debug
echo         Build using Debug configuration.
echo(
echo GENERATOR:
echo     --generator ^<name^>
echo         Specify the CMake generator.
echo         Examples: --generator Ninja
echo                   --generator "Visual Studio 17 2022"
echo                   --generator "MinGW Makefiles"
echo(
echo DEPENDENCY INSTALLATION:
echo     Order for every dependency: system -^> package manager (--try-install)
echo     -^> git clone and build (--force-install). A required dependency that is
echo     still missing is a fatal error, an optional one a warning.
echo(
echo     --try-install ^<dependency1,dependency2,...^>
echo         Install missing dependencies with the package manager
echo         (packages are unpacked into the dependencies directory:
echo         nothing is installed system wide and no admin rights are needed).
echo         Supported: all, spdlog, stb_image, eigen, blas, lapack, onednn, ffmpeg, sndfile
echo(
echo         Examples:
echo             --try-install all
echo             --try-install blas,eigen
echo(
echo     --force-install ^<dependency1,dependency2,...^>
echo         Clone and build missing dependencies from source (last resort).
echo         Large libraries (blas, lapack, onednn, ffmpeg) are built too, with a
echo         warning first: this can take a long time (logs in the dependencies directory).
echo         Supported: all, spdlog, stb_image, eigen, blas, lapack, onednn, ffmpeg, sndfile
echo(
echo     --dependency-root ^<name=path[,name=path...]^>
echo         Use your own copy of a dependency. Nothing is searched or installed for it.
echo         Put the value in double quotes.
echo         Example: --dependency-root "ffmpeg=C:\libs\ffmpeg"
echo(
echo     --dependency-dir ^<path^>
echo         Where installs and builds go (default: libraries/).
echo(
echo DEPENDENCY SELECTION:
echo     --use-dependency ^<dependency1,dependency2,...^>
echo         Enable dependencies / modules in the build.
echo         Supported: blas, lapack, eigen, onednn, opencl, vision, learn, wave
echo(
echo         Examples:
echo             --use-dependency blas,lapack
echo             --use-dependency blas,eigen,vision
echo             --use-dependency opencl
echo             --use-dependency learn,vision
echo(
echo BUILD TARGETS:
echo     --target ^<target1,target2,...^>
echo         Build only the specified targets.
echo         Examples: --target test
echo                   --target test,benchmark
echo(
echo     --target none
echo         Configure only: generate the build files but do not build.
echo         Must be the only value given to --target.
echo         Example: build.bat --use-dependency learn,vision --target none
echo(
echo SANITIZER:
echo     --sanitizer ^<name1,name2^>
echo         Enable sanitizers for tests and examples. address and thread cannot be combined.
echo         Supported: address, thread, undefined
echo         Example: --sanitizer address,undefined
echo(
echo INSTALL:
echo     --install
echo         Build the library only and install it. Uses its own build directory
echo         build/^<type^>-install. See docs/INSTALL.md.
echo(
echo     --prefix ^<path^>
echo         Where --install puts the files. The CMake default on Windows is under
echo         Program Files, which needs an administrator prompt.
echo         Example: --prefix "C:\libs\cognitive"
echo(
echo GENERAL OPTIONS:
echo     --help
echo         Display this help message and exit.
echo(
echo EXAMPLES:
echo     build.bat --release
echo     build.bat --debug --generator Ninja
echo     build.bat --try-install blas,eigen
echo     build.bat --force-install spdlog
echo     build.bat --use-dependency blas,lapack --target test
echo     build.bat --use-dependency learn,vision --target none
echo(
echo     build.bat ^^
echo         --release ^^
echo         --generator Ninja ^^
echo         --try-install all ^^
echo         --force-install spdlog,stb_image ^^
echo         --use-dependency blas,lapack,eigen,onednn,vision,learn ^^
echo         --target test,benchmark
exit /b 0
