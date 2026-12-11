include $(TAU_TEST_MAKEFILE)

CC              = $(TAU_CC)
CFLAGS          = -g -O1
RM              = /bin/rm -f
TARGET          = simple

##############################################

all:            $(TARGET)

install:        $(TARGET)

$(TARGET):      $(TARGET).c
	$(CC) $(CFLAGS) $(TARGET).c -o $@

clean:
	$(RM) $(TARGET) $(TARGET).o profile.* *.trc *.edf *.elg
##############################################
