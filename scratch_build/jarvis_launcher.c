#include <Python.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *PROJECT_DIR = "/Users/aryangoyal/Desktop/Machine Learning/ai_assiss";
static const char *VENV_PYTHON = "/Users/aryangoyal/Desktop/Machine Learning/ai_assiss/.venv/bin/python";
static const char *MAIN_PY = "/Users/aryangoyal/Desktop/Machine Learning/ai_assiss/main.py";
static const char *LOG_FILE = "/Users/aryangoyal/Desktop/Machine Learning/ai_assiss/data/jarvis_app.log";

int main(int argc, char **argv) {
    if (chdir(PROJECT_DIR) != 0) {
        perror("chdir");
        return 1;
    }

    const char *old_path = getenv("PATH");
    char new_path[4096];
    snprintf(new_path, sizeof(new_path), "/opt/homebrew/bin:/usr/local/bin:%s", old_path ? old_path : "/usr/bin:/bin");
    setenv("PATH", new_path, 1);

    mkdir("data", 0755);

    /* Redirect stdout/stderr to jarvis_app.log when launched from Finder/Dock (no interactive tty) */
    if (!isatty(STDOUT_FILENO)) {
        int fd = open(LOG_FILE, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) {
            dup2(fd, STDOUT_FILENO);
            dup2(fd, STDERR_FILENO);
            if (fd > STDERR_FILENO) {
                close(fd);
            }
        }
    }

    PyConfig config;
    PyConfig_InitPythonConfig(&config);

    PyStatus status = PyConfig_SetBytesString(&config, &config.executable, VENV_PYTHON);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    int py_argc = argc + 1;
    char **py_argv = (char **)calloc((size_t)py_argc + 1, sizeof(char *));
    if (!py_argv) {
        PyConfig_Clear(&config);
        return 1;
    }
    py_argv[0] = (char *)VENV_PYTHON;
    py_argv[1] = (char *)MAIN_PY;
    for (int i = 1; i < argc; i++) {
        py_argv[i + 1] = argv[i];
    }

    status = PyConfig_SetBytesArgv(&config, py_argc, py_argv);
    if (PyStatus_Exception(status)) {
        free(py_argv);
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    free(py_argv);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }

    return Py_RunMain();
}
