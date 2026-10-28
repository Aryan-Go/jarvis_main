#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <spawn.h>
extern char **environ;
int main(int argc, char **argv) {
  @autoreleasepool {
    // Request mic permission as the app itself so macOS attributes it to Jarvis.app
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL g){ dispatch_semaphore_signal(s); }];
    dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 120*NSEC_PER_SEC));
    NSString *proj = @"/Users/aryangoyal/Desktop/Machine Learning/ai_assiss";
    chdir([proj UTF8String]);
    NSString *py = [proj stringByAppendingString:@"/.venv/bin/python"];
    NSString *main = [proj stringByAppendingString:@"/main.py"];
    NSString *log = [proj stringByAppendingString:@"/data/jarvis_app.log"];
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, [log UTF8String], O_WRONLY|O_CREAT|O_APPEND, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    posix_spawnattr_t at; posix_spawnattr_init(&at);
    cpu_type_t cpu = CPU_TYPE_ARM64; size_t n;
    posix_spawnattr_setbinpref_np(&at, 1, &cpu, &n);
    char *args[] = {(char*)[py UTF8String], (char*)[main UTF8String], NULL};
    pid_t pid;
    if (posix_spawn(&pid, args[0], &fa, &at, args, environ) != 0) return 1;
    int st; waitpid(pid, &st, 0);
  }
  return 0;
}
