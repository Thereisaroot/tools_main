#import <Foundation/Foundation.h>
#include <Python.h>

static void check(PyStatus status) {
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *script = [[NSBundle mainBundle] pathForResource:@"bootstrap" ofType:@"py"];
        if (!script) return 1;

        // Run CPython in-process so macOS sees ShookLink, not a spawned interpreter.
        PyConfig config;
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0;
        config.site_import = 0;
        config.parse_argv = 0;
        check(PyConfig_SetBytesArgv(&config, argc, argv));
        check(PyConfig_SetBytesString(&config, &config.home, PY_HOME));
        // The PTY helper needs an interpreter, not another copy of the GUI.
        check(PyConfig_SetBytesString(&config, &config.executable, PY_EXE));
        check(PyConfig_SetBytesString(&config, &config.run_filename, script.fileSystemRepresentation));
        check(Py_InitializeFromConfig(&config));
        PyConfig_Clear(&config);
    }
    return Py_RunMain();
}
