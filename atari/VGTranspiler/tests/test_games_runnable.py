import unittest
import subprocess
import time
import os

""" This file is the ultimate integration test: "does it run for 10 seconds without crashing??"

run with command: python -m tests.test_games_runnable


I know this is bad form, but look, it's better than nothing and at least will catch some issues.

DOES NOT check if it has the proprer functionality or anything like that!

TODO: test every level, not just the first one
"""

HOW_LONG_TO_LET_RUN = 10 # how long we expect games to be able to run without crashing or terminating

# dynamically test all games in examples folder
allgames = [d for d in os.listdir('examples') if os.path.isdir(os.path.join('examples', d))]
# allgames = ['agent_test',] # for testing the test, since the list above takes > 2 mins

# MetaClasses are confusing (and cool), but actually the right thing to do. See:
# https://stackoverflow.com/questions/100003/what-are-metaclasses-in-python
# https://stackoverflow.com/questions/32899/how-do-you-generate-dynamic-parametrized-unit-tests-in-python/20870875#20870875

class AllGamesRunMeta(type):
    def __new__(mcs, name, bases, dct):
        # note: dct is the {attribute: value} dictionary

        def gen_test(gamename):
            def test(self):
                p = subprocess.Popen(['python', 'play.py', gamename])
                time.sleep(HOW_LONG_TO_LET_RUN)
                # poll() checks if process is still running
                self.assertIsNone(p.poll(), msg='{} crashed or terminated in the first {} seconds'.format(gamename, HOW_LONG_TO_LET_RUN))

                # Note: terminate() asks it to close politely, like clicking the X on a window.
                #   It doesn't seem to take effect very quickly.
                #   kill() burtally murders the process. Very quick and effective.
                #   Might cause memory leaks and stuff like that, I'm not sure, but it doesn't seem to be.
                # p.terminate()
                # time.sleep(1)
                # self.assertIsNotNone(p.poll())
                p.kill()

            return test

        for gamename in allgames:
            test_name = "testing: %s" % gamename
            # now manually set a function named test_name to be the correct test function
            dct[test_name] = gen_test(gamename)
        return type.__new__(mcs, name, bases, dct)

class AllGamesRunTest(unittest.TestCase):
    __metaclass__ = AllGamesRunMeta


if __name__ == '__main__':
    unittest.main(verbosity=2)
